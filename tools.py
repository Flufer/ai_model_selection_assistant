"""
Инструменты для ADK-агента:
  - fetch_models_tool  — парсит актуальные данные о моделях с сайта MWS
  - calculate_cost_tool — рассчитывает стоимость использования модели
"""

import json
import logging
import re
import time
from typing import Optional

import requests
from bs4 import BeautifulSoup

logger = logging.getLogger(__name__)

MWS_MODELS_URL = "https://mws.ru/docs/cloud-platform/gpt/general/gpt-models.html"
MWS_PRICING_URL = "https://mws.ru/docs/cloud-platform/gpt/general/pricing.html"
REQUEST_TIMEOUT = 15
_cache: dict = {}
_cache_ttl: dict = {}
CACHE_TTL_SECONDS = 3600


def _is_cache_valid(key: str) -> bool:
    if key not in _cache:
        return False
    return (time.time() - _cache_ttl.get(key, 0)) < CACHE_TTL_SECONDS


def _set_cache(key: str, value) -> None:
    _cache[key] = value
    _cache_ttl[key] = time.time()


def _fetch_html(url: str) -> Optional[str]:
    """Загружает HTML-страницу, возвращает текст или None при ошибке."""
    try:
        headers = {
            "User-Agent": (
                "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
                "(KHTML, like Gecko) Chrome/120.0 Safari/537.36"
            ),
            "Accept-Language": "ru-RU,ru;q=0.9,en;q=0.8",
        }
        resp = requests.get(url, headers=headers, timeout=REQUEST_TIMEOUT)
        resp.raise_for_status()
        logger.info("Fetched %s — %d bytes", url, len(resp.content))
        return resp.text
    except requests.RequestException as e:
        logger.error("Failed to fetch %s: %s", url, e)
        return None


def fetch_models_tool() -> str:
    """
    Получает актуальные данные о моделях GPT Model Hub с сайта MWS.
    Загружает страницу моделей И страницу тарификации, объединяет данные.
    Использует in-memory кеш в рамках сессии.
    """
    cache_key = "mws_models"
    if _is_cache_valid(cache_key):
        logger.info("Returning cached MWS models data")
        return json.dumps(_cache[cache_key], ensure_ascii=False)

    start = time.time()
    logger.info("Fetching MWS models page and pricing page...")
    models_html = _fetch_html(MWS_MODELS_URL)
    pricing_html = _fetch_html(MWS_PRICING_URL)

    if not models_html and not pricing_html:
        return json.dumps(
            {"error": "Не удалось загрузить данные с сайта MWS"},
            ensure_ascii=False,
        )

    # Парсим характеристики моделей (контекст, формат, разработчик)
    models_by_name: dict[str, dict] = {}
    if models_html:
        for m in _parse_models_page(models_html):
            name = m.get("name", "").strip()
            if name:
                models_by_name[name] = m

    # Парсим тарифы и добавляем к моделям
    if pricing_html:
        for p in _parse_pricing_page(pricing_html):
            name = p.get("name", "").strip()
            if not name:
                continue
            if name in models_by_name:
                models_by_name[name].update(p)
            else:
                models_by_name[name] = p

    models = list(models_by_name.values())
    elapsed = time.time() - start
    logger.info("Fetched and merged %d models in %.2fs", len(models), elapsed)

    if not models:
        raw = ""
        if models_html:
            raw += BeautifulSoup(models_html, "html.parser").get_text(separator="\n", strip=True)[:4000]
        if pricing_html:
            raw += "\n\n" + BeautifulSoup(pricing_html, "html.parser").get_text(separator="\n", strip=True)[:4000]
        return json.dumps(
            {"raw_text": raw, "warning": "Не удалось структурированно распарсить. Используй raw_text."},
            ensure_ascii=False,
        )

    result = {
        "models": models,
        "source_models_url": MWS_MODELS_URL,
        "source_pricing_url": MWS_PRICING_URL,
        "fetched_at": time.strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    _set_cache(cache_key, result)
    return json.dumps(result, ensure_ascii=False)


def _parse_models_page(html: str) -> list[dict]:
    """Парсит страницу моделей — извлекает характеристики (не цены)."""
    soup = BeautifulSoup(html, "html.parser")
    models = []

    for table in soup.find_all("table"):
        rows = table.find_all("tr")
        if not rows:
            continue
        headers = [th.get_text(strip=True).lower() for th in rows[0].find_all(["th", "td"])]
        header_text = " ".join(headers)
        if not any(kw in header_text for kw in ["параметр", "модел", "model", "разработчик"]):
            continue

        for row in rows[1:]:
            cells = [td.get_text(strip=True) for td in row.find_all(["td", "th"])]
            if not cells or all(c == "" for c in cells):
                continue
            model: dict = {}
            for i, h in enumerate(headers):
                if i >= len(cells):
                    break
                val = cells[i].strip()
                if any(kw in h for kw in ["параметр", "модел", "model", "название"]):
                    model["name"] = val
                elif any(kw in h for kw in ["разработчик", "developer", "vendor"]):
                    model["developer"] = val
                elif any(kw in h for kw in ["формат ввода", "input"]):
                    model["input_format"] = val
                elif any(kw in h for kw in ["формат вывода", "output"]):
                    model["output_format"] = val
                elif any(kw in h for kw in ["контекст", "context"]):
                    model["context_window_k"] = val
                elif any(kw in h for kw in ["размер", "параметр", "size"]):
                    model["model_size_b"] = val
            if model.get("name"):
                models.append(model)

    return models


def _parse_pricing_page(html: str) -> list[dict]:
    """Парсит страницу тарификации — извлекает цены по моделям."""
    soup = BeautifulSoup(html, "html.parser")
    pricing = []

    for table in soup.find_all("table"):
        rows = table.find_all("tr")
        if not rows:
            continue
        headers = [th.get_text(strip=True).lower() for th in rows[0].find_all(["th", "td"])]
        header_text = " ".join(headers)
        if not any(kw in header_text for kw in ["цена", "price", "стоим", "тариф", "токен", "₽"]):
            continue

        for row in rows[1:]:
            cells = [td.get_text(strip=True) for td in row.find_all(["td", "th"])]
            if not cells or all(c == "" for c in cells):
                continue
            item: dict = {}
            for i, h in enumerate(headers):
                if i >= len(cells):
                    break
                val = cells[i].strip()
                if any(kw in h for kw in ["модел", "model", "название"]):
                    item["name"] = val
                elif "входящ" in h or "input" in h:
                    item["price_input_per_1k"] = _extract_price(val)
                    item["price_input_raw"] = val
                elif "исходящ" in h or "output" in h:
                    item["price_output_per_1k"] = _extract_price(val)
                    item["price_output_raw"] = val
                elif any(kw in h for kw in ["отпускная", "unit", "единиц"]):
                    item["billing_unit_tokens"] = val
            if item.get("name"):
                pricing.append(item)

    return pricing


def _extract_price(text: str) -> Optional[float]:
    """Извлекает числовое значение цены из строки."""
    if not text:
        return None
    cleaned = re.sub(r"\s", "", text).replace(",", ".")
    matches = re.findall(r"\d+\.?\d*", cleaned)
    if matches:
        try:
            return float(matches[0])
        except ValueError:
            pass
    return None


def _extract_price_from_text(text: str, keywords: list) -> Optional[float]:
    text_lower = text.lower()
    for kw in keywords:
        idx = text_lower.find(kw)
        if idx != -1:
            snippet = text[max(0, idx - 10): idx + 60]
            price = _extract_price(snippet)
            if price is not None:
                return price
    return None


def calculate_cost_tool(
    model_name: str,
    input_tokens: int,
    output_tokens: int,
    price_input_per_1k: Optional[float] = None,
    price_output_per_1k: Optional[float] = None,
    price_per_1k: Optional[float] = None,
) -> str:
    """
    Рассчитывает стоимость использования модели.

    Args:
        model_name: Название модели
        input_tokens: Количество входящих токенов
        output_tokens: Количество исходящих токенов
        price_input_per_1k: Цена за 1000 входящих токенов (руб.)
        price_output_per_1k: Цена за 1000 исходящих токенов (руб.)
        price_per_1k: Единая цена за 1000 токенов (если нет разделения)

    Returns:
        JSON-строка с результатами расчёта
    """
    logger.info("Calculating cost for model=%s, in=%d, out=%d", model_name, input_tokens, output_tokens)

    result = {
        "model_name": model_name,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": input_tokens + output_tokens,
    }

    if price_input_per_1k is not None and price_output_per_1k is not None:
        cost_input = (input_tokens / 1000) * price_input_per_1k
        cost_output = (output_tokens / 1000) * price_output_per_1k
        cost_total = cost_input + cost_output
        result.update({
            "price_input_per_1k_tokens": price_input_per_1k,
            "price_output_per_1k_tokens": price_output_per_1k,
            "cost_input_rub": round(cost_input, 4),
            "cost_output_rub": round(cost_output, 4),
            "cost_total_rub": round(cost_total, 4),
            "formula": (
                f"({input_tokens} / 1000) × {price_input_per_1k} + "
                f"({output_tokens} / 1000) × {price_output_per_1k} = {round(cost_total, 4)} руб."
            ),
        })
    elif price_per_1k is not None:
        total_tokens = input_tokens + output_tokens
        cost_total = (total_tokens / 1000) * price_per_1k
        result.update({
            "price_per_1k_tokens": price_per_1k,
            "cost_total_rub": round(cost_total, 4),
            "formula": f"({total_tokens} / 1000) × {price_per_1k} = {round(cost_total, 4)} руб.",
        })
    else:
        result["error"] = "Не переданы тарифы для расчёта стоимости"

    return json.dumps(result, ensure_ascii=False)
