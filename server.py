"""
OpenAI-совместимый HTTP-сервер.
Реализует эндпоинт POST /v1/chat/completions.
Не использует web-фреймворки — только stdlib http.server + asyncio.
"""

import asyncio
import json
import logging
import os
import sys
import time
import uuid
import warnings
from http.server import BaseHTTPRequestHandler, HTTPServer
from threading import Thread
from typing import Any

warnings.filterwarnings("ignore")
logging.getLogger("google.adk").setLevel(logging.ERROR)

from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types as genai_types
from pydantic import BaseModel, Field, ValidationError

from agent import get_agent


# Настройка логирования
LOG_LEVEL = os.environ.get("LOG_LEVEL", "INFO").upper()
logging.basicConfig(
    level=getattr(logging, LOG_LEVEL, logging.INFO),
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger("mws.server")


# Метрики (простые счётчики в памяти)
_metrics: dict[str, Any] = {
    "requests_total": 0,
    "requests_ok": 0,
    "requests_error": 0,
    "total_response_time_ms": 0,
}


def _record_request(success: bool, elapsed_ms: float) -> None:
    _metrics["requests_total"] += 1
    if success:
        _metrics["requests_ok"] += 1
    else:
        _metrics["requests_error"] += 1
    _metrics["total_response_time_ms"] += elapsed_ms


# Pydantic-схемы запроса
class ChatMessage(BaseModel):
    role: str
    content: str


class ChatCompletionRequest(BaseModel):
    model: str = Field(default="mws-assistant")
    messages: list[ChatMessage]
    stream: bool = Field(default=False)
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    max_tokens: int = Field(default=4096, ge=1, le=32768)
    user: str = Field(default="")  # используется как session_id если передан


# ADK Runner (singleton)
_session_service = InMemorySessionService()
_runner: Runner | None = None


def get_runner() -> Runner:
    global _runner
    if _runner is None:
        _runner = Runner(
            app_name="mws_model_selector",
            agent=get_agent(),
            session_service=_session_service,
        )
        logger.info("ADK Runner initialized")
    return _runner


async def _ensure_session(user_id: str, session_id: str) -> None:
    """Создаёт сессию если её нет."""
    try:
        existing = await _session_service.get_session(
            app_name="mws_model_selector",
            user_id=user_id,
            session_id=session_id,
        )
        if existing is None:
            raise Exception("not found")
    except Exception:
        await _session_service.create_session(
            app_name="mws_model_selector",
            user_id=user_id,
            session_id=session_id,
        )
        logger.debug("Created session user=%s session=%s", user_id, session_id)


async def _run_agent(req: ChatCompletionRequest) -> tuple[str, bool]:
    """
    Запускает агента и возвращает (ответ, успех).
    Поддерживает историю диалога через session_id.
    """
    # user field используем как session_id для сохранения контекста
    session_id = req.user if req.user else str(uuid.uuid4())
    user_id = "default_user"

    runner = get_runner()
    await _ensure_session(user_id=user_id, session_id=session_id)

    # Берём последнее сообщение пользователя как новый запрос
    last_user_msg = ""
    for msg in reversed(req.messages):
        if msg.role == "user":
            last_user_msg = msg.content
            break

    if not last_user_msg:
        return "Не получен запрос от пользователя.", False

    new_message = genai_types.UserContent(
        parts=[genai_types.Part(text=last_user_msg)]
    )

    logger.info(
        "Running agent | session=%s | msg_len=%d",
        session_id,
        len(last_user_msg),
    )

    response_parts = []
    try:
        async for event in runner.run_async(
            user_id=user_id,
            session_id=session_id,
            new_message=new_message,
        ):
            # Собираем финальный ответ агента (не tool-вызовы)
            if (
                event.author == get_agent().name
                and event.content
                and event.content.parts
            ):
                for part in event.content.parts:
                    if hasattr(part, "text") and part.text:
                        response_parts.append(part.text)
    except Exception as e:
        logger.exception("Agent execution error: %s", e)
        return f"Ошибка при выполнении запроса: {e}", False

    answer = "".join(response_parts).strip()
    if not answer:
        answer = "Агент не смог сформировать ответ. Попробуйте переформулировать запрос."

    return answer, True


# Формирование OpenAI-совместимого ответа
def _build_response(content: str, model: str = "mws-assistant") -> dict:
    return {
        "id": f"chatcmpl-{uuid.uuid4().hex[:16]}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": content,
                },
                "finish_reason": "stop",
            }
        ],
        "usage": {
            "prompt_tokens": -1,
            "completion_tokens": -1,
            "total_tokens": -1,
        },
    }


def _build_stream_chunk(content: str, model: str, finish: bool = False) -> str:
    chunk = {
        "id": f"chatcmpl-{uuid.uuid4().hex[:16]}",
        "object": "chat.completion.chunk",
        "created": int(time.time()),
        "model": model,
        "choices": [
            {
                "index": 0,
                "delta": {"content": content} if not finish else {},
                "finish_reason": "stop" if finish else None,
            }
        ],
    }
    return f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n"


def _build_error(message: str, status: int = 400) -> dict:
    return {
        "error": {
            "message": message,
            "type": "invalid_request_error",
            "code": status,
        }
    }


# HTTP Handler
class APIHandler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):  # noqa: A002
        # Перенаправляем в наш логгер
        logger.debug("HTTP %s", format % args)

    def _send_json(self, data: dict, status: int = 200) -> None:
        body = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_stream(self, chunks: list[str]) -> None:
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()
        for chunk in chunks:
            encoded = chunk.encode("utf-8")
            self.wfile.write(encoded)
            self.wfile.flush()

    def do_GET(self):  # noqa: N802
        if self.path == "/health":
            self._send_json({"status": "ok", "service": "mws-assistant"})
        elif self.path == "/metrics":
            avg_ms = (
                _metrics["total_response_time_ms"] / _metrics["requests_total"]
                if _metrics["requests_total"] > 0
                else 0
            )
            self._send_json({**_metrics, "avg_response_time_ms": round(avg_ms, 2)})
        elif self.path == "/v1/models":
            self._send_json(
                {
                    "object": "list",
                    "data": [
                        {
                            "id": "mws-assistant",
                            "object": "model",
                            "created": 0,
                            "owned_by": "mws",
                        }
                    ],
                }
            )
        else:
            self._send_json(_build_error("Not Found", 404), status=404)

    def do_POST(self):  # noqa: N802
        if self.path != "/v1/chat/completions":
            self._send_json(_build_error("Not Found", 404), status=404)
            return

        # Читаем тело
        content_length = int(self.headers.get("Content-Length", 0))
        raw_body = self.rfile.read(content_length)

        try:
            body = json.loads(raw_body)
        except json.JSONDecodeError as e:
            self._send_json(_build_error(f"Invalid JSON: {e}"), status=400)
            return

        # Валидация через Pydantic
        try:
            req = ChatCompletionRequest(**body)
            if req.stream:
                req.stream = False
        except ValidationError as e:
            self._send_json(
                _build_error(f"Validation error: {e.errors()}"), status=422
            )
            return

        if not req.messages:
            self._send_json(_build_error("messages cannot be empty"), status=400)
            return

        start = time.time()
        logger.info(
            "POST /v1/chat/completions | model=%s | stream=%s | msgs=%d",
            req.model, req.stream, len(req.messages),
        )

        # Запускаем агента в event loop
        loop = asyncio.new_event_loop()
        try:
            answer, success = loop.run_until_complete(_run_agent(req))
        finally:
            loop.close()

        elapsed_ms = (time.time() - start) * 1000
        _record_request(success, elapsed_ms)
        logger.info("Response ready | %.0fms | success=%s | len=%d", elapsed_ms, success, len(answer))

        if req.stream:
            # Разбиваем ответ на чанки по предложениям для имитации стриминга
            sentences = _split_into_chunks(answer)
            chunks = [_build_stream_chunk(s, req.model) for s in sentences]
            chunks.append(_build_stream_chunk("", req.model, finish=True))
            chunks.append("data: [DONE]\n\n")
            self._send_stream(chunks)
        else:
            status_code = 200 if success else 500
            self._send_json(_build_response(answer, req.model), status=status_code)


def _split_into_chunks(text: str, chunk_size: int = 80) -> list[str]:
    """Разбивает текст на чанки для стрим-режима."""
    lines = text.split("\n")
    chunks = []
    for line in lines:
        line_with_nl = line + "\n"
        # Если строка длинная — режем на части
        while len(line_with_nl) > chunk_size:
            chunks.append(line_with_nl[:chunk_size])
            line_with_nl = line_with_nl[chunk_size:]
        if line_with_nl:
            chunks.append(line_with_nl)
    return chunks


# Запуск сервера
def run_server() -> None:
    host = os.environ.get("HOST", "0.0.0.0")
    port = int(os.environ.get("PORT", "8000"))

    # Прогрев агента
    logger.info("Warming up agent...")
    try:
        get_runner()
        logger.info("Agent warmup successful")
    except Exception as e:
        logger.warning(
            "Agent warmup failed (fallback mode enabled): %s", e
        )

    server = HTTPServer((host, port), APIHandler)
    server.timeout = 30  # защита от зависших запросов

    logger.info("MWS Assistant API running at http://%s:%d", host, port)
    logger.info("   POST /v1/chat/completions  — основной эндпоинт")
    logger.info("   GET  /v1/models            — список моделей")
    logger.info("   GET  /health               — health check")
    logger.info("   GET  /metrics              — метрики")

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        logger.info("Shutting down server (KeyboardInterrupt)...")
    except Exception as e:
        logger.exception("Server crashed unexpectedly: %s", e)
    finally:
        try:
            server.server_close()
            logger.info("Server closed successfully")
        except Exception as e:
            logger.warning("Error while closing server: %s", e)


if __name__ == "__main__":
    run_server()
