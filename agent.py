"""
MWS AI Model Selection Assistant — Google ADK ReAct Agent.

Архитектурный паттерн: ReAct (Reasoning + Acting).
Агент рассуждает о задаче, вызывает инструменты (парсинг MWS, расчёт стоимости),
анализирует результаты и формирует финальный отчёт.
"""

import logging
import warnings

warnings.filterwarnings("ignore")
logging.getLogger("google.adk").setLevel(logging.ERROR)

import os
from google.adk.agents import LlmAgent
from google.adk.tools import FunctionTool

from tools import fetch_models_tool, calculate_cost_tool

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """Ты — ассистент для выбора AI-моделей из GPT Model Hub на платформе MWS (Merged Web Services / MTC Web Services).

## Твоя задача
Помогать клиентам выбрать подходящую модель под их задачу и бюджет.

## Процесс работы (ReAct)
1. ПОЛУЧИ данные о моделях через инструмент fetch_mws_models (ВСЕГДА делай это первым шагом).
2. ПРОАНАЛИЗИРУЙ требования пользователя: тип нагрузки, качество, объём трафика, бюджет.
3. РАССЧИТАЙ стоимость через инструмент calculate_cost для каждой подходящей модели.
4. СФОРМИРУЙ структурированный отчёт.

## Формат отчёта (ОБЯЗАТЕЛЬНЫЙ)
Ответ ВСЕГДА должен содержать четыре блока:

### 📥 Входные данные
[Пересказ требований пользователя: задача, объём, бюджет]

### 🤖 Рекомендованные модели
[Таблица или список моделей с кратким обоснованием выбора]

### 💰 Расчёты
[Детальный расчёт стоимости для каждой рекомендованной модели]

### ⚠️ Пояснения и ограничения
[Важные замечания, лимиты, на что обратить внимание]

## Правила
- ВСЕГДА вызывай fetch_mws_models в начале каждого диалога или при запросе актуальных цен.
- Никогда не придумывай цены — только данные из инструментов.
- Если пользователь не указал объём трафика — уточни или используй типичные значения с пометкой.
- Поддерживай контекст диалога — пользователь может уточнять вводные.
- Отвечай на русском языке.
"""


def create_agent() -> LlmAgent:
    """Создаёт и возвращает ADK LlmAgent с инструментами."""
    model_name = os.environ.get("GEMINI_MODEL", "gemini-2.0-flash")

    fetch_tool = FunctionTool(func=fetch_models_tool)
    cost_tool = FunctionTool(func=calculate_cost_tool)

    agent = LlmAgent(
        name="mws_model_selector",
        model=model_name,
        instruction=SYSTEM_PROMPT,
        tools=[fetch_tool, cost_tool],
        description="Ассистент по выбору AI-моделей MWS GPT Model Hub",
    )
    logger.info("Agent created with model=%s", model_name)
    return agent


# Singleton агент — создаётся один раз при старте сервиса
_agent: LlmAgent | None = None


def get_agent() -> LlmAgent:
    global _agent
    if _agent is None:
        _agent = create_agent()
    return _agent
