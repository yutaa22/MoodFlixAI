"""Shared OpenRouter LLM client with automatic model fallback and JSON parsing."""

import json
import logging
import re
from typing import Any, Dict, List, Optional, Tuple
from openai import OpenAI

import config

logger = logging.getLogger(__name__)

# Known deprecated free slugs on OpenRouter so fresh sessions skip dead 404 endpoints immediately
LEGACY_RETIRED_SLUGS = {
    "google/gemma-3-27b-it:free",
    "meta-llama/llama-3-8b-instruct:free",
}


def parse_json_robustly(text: str) -> Dict[str, Any]:
    """Extract and parse a JSON object from LLM text output."""
    clean_text = re.sub(r"^```(?:json)?\s*", "", text.strip(), flags=re.MULTILINE)
    clean_text = re.sub(r"\s*```$", "", clean_text, flags=re.MULTILINE).strip()

    start_idx = clean_text.find("{")
    end_idx = clean_text.rfind("}")
    if start_idx != -1 and end_idx != -1 and end_idx > start_idx:
        clean_text = clean_text[start_idx : end_idx + 1]

    parsed = json.loads(clean_text)
    if not isinstance(parsed, dict):
        raise ValueError("LLM response JSON is not an object.")
    return parsed


class OpenRouterJSONClient:
    """Resilient OpenRouter chat-completions client that returns parsed JSON dicts."""

    def __init__(self) -> None:
        self.api_key = config.OPENROUTER_API_KEY.strip() if config.OPENROUTER_API_KEY else ""
        self.client: Optional[OpenAI] = None
        if self.api_key and self.api_key != "your_openrouter_api_key_here":
            self.client = OpenAI(
                base_url=config.OPENROUTER_BASE_URL,
                api_key=self.api_key,
                timeout=22.0,
                max_retries=0,
                default_headers={
                    "HTTP-Referer": "http://localhost:8501",
                    "X-Title": "MoodFlix AI",
                },
            )
        self._retired_models: set[str] = set(LEGACY_RETIRED_SLUGS)
        self._preferred_model: Optional[str] = None

    @property
    def is_available(self) -> bool:
        """Whether an OpenRouter API key is configured."""
        return self.client is not None

    def _candidate_models(self) -> List[str]:
        """Return ordered, deduplicated candidate model IDs."""
        raw_order: List[str] = []
        if self._preferred_model:
            raw_order.append(self._preferred_model)
        if config.DEFAULT_LLM_MODEL:
            raw_order.append(config.DEFAULT_LLM_MODEL)
        raw_order.extend(getattr(config, "LLM_CANDIDATE_MODELS", []))
        if config.FALLBACK_LLM_MODEL:
            raw_order.append(config.FALLBACK_LLM_MODEL)

        deduped: List[str] = []
        for model_id in raw_order:
            if model_id and model_id not in deduped and model_id not in self._retired_models:
                deduped.append(model_id)
        return deduped

    def complete_json(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.2,
        max_tokens: int = 1800,
    ) -> Tuple[Dict[str, Any], str]:
        """Call OpenRouter across candidate models and return `(parsed_json, model_used)`."""
        if not self.client:
            raise RuntimeError("OpenRouter API client is not configured.")

        candidates = self._candidate_models()
        if not candidates:
            raise RuntimeError("No candidate LLM models available.")

        last_error: Optional[Exception] = None
        for model_id in candidates:
            try:
                logger.info("Calling OpenRouter model: %s", model_id)
                response = self.client.chat.completions.create(
                    model=model_id,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                    temperature=temperature,
                    max_tokens=max_tokens,
                )
                choice = response.choices[0]
                message = choice.message
                raw_content = message.content or ""
                if not raw_content.strip():
                    reasoning_text = getattr(message, "reasoning", None) or ""
                    if "{" in reasoning_text and "}" in reasoning_text:
                        raw_content = reasoning_text

                if not raw_content.strip():
                    raise ValueError(f"Empty response content from {model_id}.")

                parsed = parse_json_robustly(raw_content)
                used_model = getattr(response, "model", None) or model_id
                self._preferred_model = model_id
                return parsed, used_model

            except Exception as exc:
                err_str = str(exc)
                last_error = exc
                if "404" in err_str or "unavailable for free" in err_str.lower():
                    logger.warning("Retiring unavailable OpenRouter model %s: %s", model_id, err_str)
                    self._retired_models.add(model_id)
                else:
                    logger.warning("OpenRouter call failed on %s: %s", model_id, err_str)

        raise RuntimeError(f"All OpenRouter candidate models failed. Last error: {last_error}")
