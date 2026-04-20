"""
Автотесты для:
  - расчёта стоимости (calculate_cost_tool)
  - парсинга данных о моделях (_parse_models_page, _parse_pricing_page, _extract_price)
  - валидации запросов (ChatCompletionRequest)
"""

import json
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest
from tools import calculate_cost_tool, _extract_price, _parse_models_page, _parse_pricing_page
from server import ChatCompletionRequest, _build_response, _split_into_chunks


# Тесты calculate_cost_tool

class TestCalculateCost:
    def test_split_pricing(self):
        result = json.loads(calculate_cost_tool(
            model_name="test-model", input_tokens=10000, output_tokens=5000,
            price_input_per_1k=1.0, price_output_per_1k=2.0,
        ))
        assert result["cost_input_rub"] == 10.0
        assert result["cost_output_rub"] == 10.0
        assert result["cost_total_rub"] == 20.0

    def test_unified_pricing(self):
        result = json.loads(calculate_cost_tool(
            model_name="model-x", input_tokens=2000, output_tokens=3000, price_per_1k=5.0,
        ))
        assert result["cost_total_rub"] == 25.0
        assert result["total_tokens"] == 5000

    def test_zero_tokens(self):
        result = json.loads(calculate_cost_tool(
            model_name="model-z", input_tokens=0, output_tokens=0,
            price_input_per_1k=10.0, price_output_per_1k=10.0,
        ))
        assert result["cost_total_rub"] == 0.0

    def test_large_volume(self):
        result = json.loads(calculate_cost_tool(
            model_name="model-heavy", input_tokens=1_000_000, output_tokens=500_000,
            price_input_per_1k=0.5, price_output_per_1k=1.5,
        ))
        assert result["cost_total_rub"] == 1250.0

    def test_no_prices_returns_error(self):
        result = json.loads(calculate_cost_tool(model_name="no-price", input_tokens=1000, output_tokens=1000))
        assert "error" in result

    def test_formula_is_present(self):
        result = json.loads(calculate_cost_tool(
            model_name="check-formula", input_tokens=1000, output_tokens=2000,
            price_input_per_1k=2.0, price_output_per_1k=4.0,
        ))
        assert "formula" in result
        assert "руб." in result["formula"]

    def test_fractional_price(self):
        result = json.loads(calculate_cost_tool(
            model_name="cheap", input_tokens=500, output_tokens=500, price_per_1k=0.15,
        ))
        assert result["cost_total_rub"] == pytest.approx(0.15, rel=1e-4)


# Тесты парсера цен

class TestExtractPrice:
    def test_simple_integer(self):
        assert _extract_price("5") == 5.0

    def test_float_with_dot(self):
        assert _extract_price("1.5") == 1.5

    def test_float_with_comma(self):
        assert _extract_price("1,5") == 1.5

    def test_with_currency(self):
        assert _extract_price("10 руб.") == 10.0

    def test_with_unit(self):
        assert _extract_price("2.5 руб./1000 токенов") == 2.5

    def test_spaced_thousands(self):
        assert _extract_price("1 000") == 1000.0

    def test_empty_string(self):
        assert _extract_price("") is None

    def test_no_number(self):
        assert _extract_price("нет данных") is None


# Тесты парсера страницы моделей

SAMPLE_MODELS_HTML = """
<html><body>
<table>
  <tr>
    <th>Параметр</th><th>Разработчик</th>
    <th>Формат ввода</th><th>Формат вывода</th>
    <th>Контекст, в тысячах токенов</th>
  </tr>
  <tr><td>gemini-flash</td><td>Google</td><td>Text</td><td>Text</td><td>128</td></tr>
  <tr><td>gemini-pro</td><td>Google</td><td>Text</td><td>Text</td><td>128</td></tr>
</table>
</body></html>
"""

SAMPLE_PRICING_HTML = """
<html><body>
<table>
  <tr>
    <th>Модель</th>
    <th>Цена за 1000 входящих токенов</th>
    <th>Цена за 1000 исходящих токенов</th>
    <th>Отпускная единица, в токенах</th>
  </tr>
  <tr><td>gemini-flash</td><td>0,5 руб.</td><td>1,5 руб.</td><td>100</td></tr>
  <tr><td>gemini-pro</td><td>2,0 руб.</td><td>6,0 руб.</td><td>100</td></tr>
</table>
</body></html>
"""


class TestParseModelsPage:
    def test_parses_model_names(self):
        models = _parse_models_page(SAMPLE_MODELS_HTML)
        names = [m["name"] for m in models]
        assert "gemini-flash" in names
        assert "gemini-pro" in names

    def test_parses_developer(self):
        models = _parse_models_page(SAMPLE_MODELS_HTML)
        flash = next(m for m in models if m["name"] == "gemini-flash")
        assert flash.get("developer") == "Google"

    def test_empty_html(self):
        assert _parse_models_page("<html><body></body></html>") == []

    def test_returns_list(self):
        assert isinstance(_parse_models_page(SAMPLE_MODELS_HTML), list)


class TestParsePricingPage:
    def test_parses_model_names(self):
        pricing = _parse_pricing_page(SAMPLE_PRICING_HTML)
        names = [p["name"] for p in pricing]
        assert "gemini-flash" in names

    def test_parses_input_price(self):
        pricing = _parse_pricing_page(SAMPLE_PRICING_HTML)
        flash = next(p for p in pricing if p["name"] == "gemini-flash")
        assert flash.get("price_input_per_1k") == 0.5

    def test_parses_output_price(self):
        pricing = _parse_pricing_page(SAMPLE_PRICING_HTML)
        pro = next(p for p in pricing if p["name"] == "gemini-pro")
        assert pro.get("price_output_per_1k") == 6.0

    def test_empty_html(self):
        assert _parse_pricing_page("<html><body></body></html>") == []


# Тесты валидации запроса

class TestChatCompletionRequest:
    def test_valid_request(self):
        req = ChatCompletionRequest(model="mws-assistant", messages=[{"role": "user", "content": "Привет"}])
        assert req.model == "mws-assistant"
        assert req.stream is False

    def test_defaults(self):
        req = ChatCompletionRequest(messages=[{"role": "user", "content": "test"}])
        assert req.temperature == 0.7
        assert req.max_tokens == 4096

    def test_stream_flag(self):
        req = ChatCompletionRequest(messages=[{"role": "user", "content": "x"}], stream=True)
        assert req.stream is True

    def test_invalid_temperature(self):
        from pydantic import ValidationError
        with pytest.raises(ValidationError):
            ChatCompletionRequest(messages=[{"role": "user", "content": "x"}], temperature=5.0)

    def test_session_via_user_field(self):
        req = ChatCompletionRequest(messages=[{"role": "user", "content": "x"}], user="session-abc")
        assert req.user == "session-abc"


# Тесты утилит сервера

class TestServerUtils:
    def test_build_response_structure(self):
        resp = _build_response("Тест")
        assert resp["object"] == "chat.completion"
        assert resp["choices"][0]["message"]["role"] == "assistant"
        assert resp["choices"][0]["message"]["content"] == "Тест"

    def test_build_response_has_id(self):
        assert _build_response("x")["id"].startswith("chatcmpl-")

    def test_split_chunks_preserves_content(self):
        text = "Привет!\nКак дела?"
        assert "Привет" in "".join(_split_into_chunks(text, chunk_size=100))

    def test_split_chunks_long_line(self):
        text = "A" * 300
        chunks = _split_into_chunks(text, chunk_size=80)
        assert len(chunks) >= 3
        assert "".join(chunks).strip() == text
