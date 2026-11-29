"""Unit tests for train/inference config separation and LLM env validation."""

import pytest

from yc_rag.config import LLMSettings, load_params
from yc_rag.llm.client import strip_thinking


def test_strip_thinking_removes_think_blocks() -> None:
    raw = "<think>\nрассуждение\n</think>\nИтоговый ответ."
    assert strip_thinking(raw) == "Итоговый ответ."
    assert strip_thinking("Чистый ответ.") == "Чистый ответ."


def test_load_params_has_train_and_inference_sections() -> None:
    params = load_params("params.yaml")
    assert params.train.data.locale == "ru"
    assert params.train.split.seed == 42
    assert params.inference.model_version
    assert params.inference.top_k >= 1


def test_llm_settings_validate_fails_when_missing() -> None:
    settings = LLMSettings(_env_file=None, llm_base_url="", llm_model="")
    with pytest.raises(ValueError, match="LLM_BASE_URL"):
        settings.validate_llm_ready()


def test_llm_settings_validate_passes_when_configured() -> None:
    settings = LLMSettings(
        _env_file=None,
        llm_base_url="http://localhost:8001/v1",
        llm_model="Qwen/Qwen2.5-7B-Instruct",
    )
    settings.validate_llm_ready()
