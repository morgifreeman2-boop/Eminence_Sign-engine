"""
EMINENCE SIGN
COMMON AI API CONNECTOR

Connects text-based AI agents to:
- Google Gemini
- Groq
- OpenRouter

Uses configuration from config/ai_models.py.

No third-party Python packages required.
"""

from __future__ import annotations

import json
import os
import sys
import time
import urllib.error
import urllib.request

from pathlib import Path


# ==================================================
# 1. LOAD PROJECT CONFIGURATION
# ==================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.ai_models import (
    AI_MODELS,
    MODELS,
    PROVIDERS,
    get_stage_config,
    get_api_key,
)


# ==================================================
# 2. CONNECTOR SETTINGS
# ==================================================

REQUEST_TIMEOUT = int(os.getenv("AI_REQUEST_TIMEOUT", "120"))

MAX_RETRIES = 3

RETRYABLE_HTTP_CODES = (500, 502, 503, 504)


# ==================================================
# 3. CUSTOM ERRORS
# ==================================================

class AIConnectorError(Exception):
    """Base error for AI connector failures."""


class AuthenticationError(AIConnectorError):
    """Raised when API authentication fails."""


class QuotaExceededError(AIConnectorError):
    """Raised when a provider rejects a request due to quota or rate limits."""


class ProviderUnavailableError(AIConnectorError):
    """Raised when a provider is temporarily unavailable."""


# ==================================================
# 4. LOGGING
# ==================================================

def log(message: str) -> None:
    print(f"[AI Connector] {message}", flush=True)


# ==================================================
# 5. ANIMATION PROVIDER CREDENTIALS
# ==================================================

ANIMATION_API_KEY_ENV = {
    "huggingface": "HF_TOKEN",
    "ltx": "LTX_API_KEY",
    "novita": "NOVITA_API_KEY",
    "piapi": "PIAPI_API_KEY",
    "replicate": "REPLICATE_API_TOKEN",
    "runway": "RUNWAYML_API_SECRET",
    "segmind": "SEGMIND_API_KEY",
}


def get_animation_api_key(provider_id: str) -> str:
    """
    Retrieve an animation provider API key securely.

    API keys are read from environment variables.
    Never store API keys directly in Python source code.
    """

    provider_id = provider_id.lower().strip()

    if provider_id not in ANIMATION_API_KEY_ENV:
        raise AIConnectorError(
            f"Unsupported animation provider: {provider_id}"
        )

    env_name = ANIMATION_API_KEY_ENV[provider_id]
    api_key = os.getenv(env_name)

    if not api_key:
        raise AuthenticationError(
            f"Missing API key for {provider_id}. "
            f"Set environment variable: {env_name}"
        )

    return api_key.strip()


def check_animation_credentials() -> dict:
    """
    Check which animation provider credentials are available.

    Does not make API requests or reveal secret values.
    """

    results = {}

    for provider_id, env_name in ANIMATION_API_KEY_ENV.items():

        api_key_present = bool(os.getenv(env_name))

        results[provider_id] = {
            "status": (
                "CREDENTIAL_PRESENT"
                if api_key_present
                else "MISSING_API_KEY"
            ),
            "environment_variable": env_name,
            "api_key_present": api_key_present,
        }

    return results

# ==================================================
# 6. HTTP REQUEST HANDLER
# ==================================================

def send_request(url: str, payload: dict, headers: dict) -> dict:
    """Send a JSON POST request and handle API errors."""

    data = json.dumps(payload).encode("utf-8")

    request = urllib.request.Request(
        url,
        data=data,
        headers={
            "Content-Type": "application/json",
            **headers,
        },
        method="POST",
    )

    for attempt in range(1, MAX_RETRIES + 1):

        try:
            with urllib.request.urlopen(
                request,
                timeout=REQUEST_TIMEOUT,
            ) as response:

                result = json.loads(
                    response.read().decode("utf-8")
                )

                if not isinstance(result, dict):
                    raise AIConnectorError(
                        "Provider returned an unexpected response format."
                    )

                return result

        except urllib.error.HTTPError as exc:

            error_body = exc.read().decode(
                "utf-8",
                errors="replace",
            )

            if exc.code in (401, 403):
                raise AuthenticationError(
                    f"API authentication failed: HTTP {exc.code}. "
                    "Check the provider's API key and permissions."
                ) from exc

            if exc.code == 429:
                raise QuotaExceededError(
                    f"Provider quota or rate limit reached: {error_body}"
                ) from exc

            if exc.code in RETRYABLE_HTTP_CODES:

                if attempt < MAX_RETRIES:
                    wait = min(2 ** attempt, 20)

                    log(
                        f"Temporary HTTP {exc.code}. "
                        f"Retrying in {wait}s "
                        f"({attempt}/{MAX_RETRIES})."
                    )

                    time.sleep(wait)
                    continue

                raise ProviderUnavailableError(
                    f"Provider unavailable after retries: HTTP {exc.code}."
                ) from exc

            raise AIConnectorError(
                f"API request failed: HTTP {exc.code}: {error_body}"
            ) from exc

        except urllib.error.URLError as exc:

            if attempt < MAX_RETRIES:
                wait = min(2 ** attempt, 20)

                log(
                    f"Network error. Retrying in {wait}s: {exc}"
                )

                time.sleep(wait)
                continue

            raise ProviderUnavailableError(
                f"Network request failed: {exc}"
            ) from exc

        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            raise AIConnectorError(
                f"Provider returned invalid JSON: {exc}"
            ) from exc

    raise ProviderUnavailableError(
        "Request failed after all retry attempts."
    )


# ==================================================
# 7. GEMINI RESPONSE HANDLER
# ==================================================

def extract_gemini_text(response: dict) -> str:
    """Extract generated text from a Gemini response."""

    candidates = response.get("candidates") or []

    if not candidates:
        feedback = response.get("promptFeedback", {})

        raise AIConnectorError(
            "Gemini returned no candidates: "
            + json.dumps(feedback, ensure_ascii=False)
        )

    candidate = candidates[0]

    finish_reason = candidate.get("finishReason", "UNKNOWN")

    if finish_reason == "MAX_TOKENS":
        raise AIConnectorError(
            "Gemini reached its output token limit."
        )

    parts = candidate.get("content", {}).get("parts", [])

    text_parts = [
        part.get("text", "")
        for part in parts
        if isinstance(part, dict) and part.get("text")
    ]

    result = "\n".join(text_parts).strip()

    if not result:
        raise AIConnectorError(
            f"Gemini returned no text. Finish reason: {finish_reason}"
        )

    return result


# ==================================================
# 8. OPENAI-COMPATIBLE RESPONSE HANDLER
# ==================================================

def extract_chat_text(response: dict) -> str:
    """Extract generated text from Groq or OpenRouter."""

    choices = response.get("choices") or []

    if not choices:
        raise AIConnectorError(
            "Provider returned no response choices."
        )

    message = choices[0].get("message", {})
    content = message.get("content")

    if isinstance(content, str):
        result = content.strip()

    elif isinstance(content, list):
        result = "\n".join(
            item.get("text", "")
            for item in content
            if isinstance(item, dict)
            and item.get("text")
        ).strip()

    else:
        result = ""

    if not result:
        raise AIConnectorError(
            "Provider returned an empty text response."
        )

    return result


# ==================================================
# 9. GEMINI REQUEST
# ==================================================

def request_gemini(
    model_id: str,
    api_key: str,
    prompt: str,
    system_instruction: str | None,
    temperature: float,
    max_output_tokens: int,
) -> str:

    url = (
        "https://generativelanguage.googleapis.com/v1beta/models/"
        f"{model_id}:generateContent"
    )

    payload = {
        "contents": [
            {
                "role": "user",
                "parts": [{"text": prompt}],
            }
        ],
        "generationConfig": {
            "temperature": temperature,
            "maxOutputTokens": max_output_tokens,
        },
    }

    if system_instruction:
        payload["systemInstruction"] = {
            "parts": [{"text": system_instruction}]
        }

    response = send_request(
        url,
        payload,
        {
            "x-goog-api-key": api_key,
        },
    )

    return extract_gemini_text(response)


# ==================================================
# 10. GROQ / OPENROUTER REQUEST
# ==================================================

def request_chat_provider(
    provider_id: str,
    model_id: str,
    api_key: str,
    prompt: str,
    system_instruction: str | None,
    temperature: float,
    max_output_tokens: int,
) -> str:

    provider = PROVIDERS[provider_id]

    url = provider["base_url"].rstrip("/") + "/chat/completions"

    messages = []

    if system_instruction:
        messages.append({
            "role": "system",
            "content": system_instruction,
        })

    messages.append({
        "role": "user",
        "content": prompt,
    })

    payload = {
        "model": model_id,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_output_tokens,
    }

    response = send_request(
        url,
        payload,
        {
            "Authorization": f"Bearer {api_key}",
        },
    )

    return extract_chat_text(response)


# ==================================================
# 11. MAIN AGENT INTERFACE
# ==================================================

def generate_text(
    stage: str,
    prompt: str,
    *,
    system_instruction: str | None = None,
    temperature: float = 0.7,
    max_output_tokens: int = 4000,
) -> str:
    """
    Generate text using the model assigned to a production stage.

    Example:
        result = generate_text(
            "idea_generation",
            "Suggest five physics video ideas."
        )
    """

    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("Prompt cannot be empty.")

    if not 0 <= temperature <= 2:
        raise ValueError("Temperature must be between 0 and 2.")

    if max_output_tokens <= 0:
        raise ValueError("max_output_tokens must be positive.")

    stage_config = get_stage_config(stage)

    if not stage_config.get("enabled", False):
        raise AIConnectorError(
            f"The production stage '{stage}' is disabled."
        )

    model_name = stage_config.get("model")

    if not model_name:
        raise AIConnectorError(
            f"No AI model is assigned to stage '{stage}'."
        )

    if model_name not in MODELS:
        raise AIConnectorError(
            f"Unknown model assignment: {model_name}"
        )

    model_config = MODELS[model_name]

    provider_id = model_config["provider"]
    model_id = model_config["model_id"]

    provider = PROVIDERS[provider_id]

    provider_type = provider.get("type")

    if provider_type not in ("llm", "llm_fallback"):
        raise AIConnectorError(
            f"{provider['name']} is not a text-generation provider. "
            "Use its specialised connector instead."
        )

    api_key = get_api_key(provider_id)

    if not api_key:
        raise AuthenticationError(
            f"Missing API key. Set the environment variable: "
            f"{provider['api_key_env']}"
        )

    log(
        f"Stage: {stage} | "
        f"Provider: {provider['name']} | "
        f"Model: {model_id}"
    )

    if provider_id == "google":

        result = request_gemini(
            model_id,
            api_key,
            prompt,
            system_instruction,
            temperature,
            max_output_tokens,
        )

    elif provider_id in ("groq", "openrouter"):

        result = request_chat_provider(
            provider_id,
            model_id,
            api_key,
            prompt,
            system_instruction,
            temperature,
            max_output_tokens,
        )

    else:
        raise AIConnectorError(
            f"No text API handler exists for provider: {provider_id}"
        )

    log(f"Successfully generated text for stage: {stage}")

    return result


# ==================================================
# 12. CONFIGURATION CHECK
# ==================================================

def check_stage(stage: str) -> dict:
    """Check stage configuration without making an API request."""

    try:
        stage_config = get_stage_config(stage)

        model_name = stage_config.get("model")

        if not stage_config.get("enabled"):
            return {
                "stage": stage,
                "status": "DISABLED",
            }

        if not model_name:
            return {
                "stage": stage,
                "status": "NO_MODEL_ASSIGNED",
            }

        model_config = MODELS[model_name]
        provider_id = model_config["provider"]

        if provider_id not in PROVIDERS:
            return {
                "stage": stage,
                "status": "INVALID_PROVIDER",
            }

        api_key_present = bool(get_api_key(provider_id))

        return {
            "stage": stage,
            "status": (
                "CONFIGURED"
                if api_key_present
                else "MISSING_API_KEY"
            ),
            "provider": provider_id,
            "model": model_config["model_id"],
            "api_key_present": api_key_present,
        }

    except (ValueError, KeyError) as exc:
        return {
            "stage": stage,
            "status": "CONFIGURATION_ERROR",
            "error": str(exc),
        }
