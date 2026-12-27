
"""
EMINENCE SIGN
AI MODEL CONFIGURATION

Central registry for all AI providers, models and production tools.

API keys must be stored in GitHub Secrets.
This file does not make API calls.
"""

# ==================================================
# 1. PROVIDER REGISTRY
# ==================================================

PROVIDERS = {

    "google": {
        "name": "Google Gemini",
        "api_key_env": "GEMINI_API_KEY",
        "base_url": (
            "https://generativelanguage.googleapis.com"
        ),
        "type": "llm",
    },

    "groq": {
        "name": "Groq",
        "api_key_env": "GROQ_API_KEY",
        "base_url": "https://api.groq.com/openai/v1",
        "type": "llm",
    },

    "cloudflare": {
        "name": "Cloudflare Workers AI",
        "api_key_env": "CLOUDFLARE_API_TOKEN",
        "account_id_env": "CLOUDFLARE_ACCOUNT_ID",
        "base_url": (
            "https://api.cloudflare.com/client/v4/accounts"
        ),
        "type": "image_generation",
    },

    "elevenlabs": {
        "name": "ElevenLabs",
        "api_key_env": "ELEVENLABS_API_KEY",
        "base_url": "https://api.elevenlabs.io/v1",
        "type": "text_to_speech",
        "commercial_use_verified": False,
    },

    "openrouter": {
        "name": "OpenRouter",
        "api_key_env": "OPENROUTER_API_KEY",
        "base_url": "https://openrouter.ai/api/v1",
        "type": "llm_fallback",
    },

}


# ==================================================
# 2. MODEL REGISTRY
# ==================================================

MODELS = {

    "gemini_flash_lite": {
        "provider": "google",
        "model_id": "gemini-3.5-flash-lite",
        "purpose": "Research synthesis and structured review",
    },

    "groq_gpt_oss_120b": {
        "provider": "groq",
        "model_id": "openai/gpt-oss-120b",
        "purpose": "Reasoning, ideation and scriptwriting",
    },

    "flux_schnell": {
        "provider": "cloudflare",
        "model_id": "@cf/black-forest-labs/flux-1-schnell",
        "purpose": "Text-to-image generation",
    },

    "elevenlabs_tts": {
        "provider": "elevenlabs",
        "model_id": "eleven_multilingual_v2",
        "purpose": "Narration voice generation",
    },

    "openrouter_free": {
        "provider": "openrouter",
        "model_id": "openrouter/free",
        "purpose": "Optional free-model fallback",
    },

}


# ==================================================
# 3. PRODUCTION STAGE ASSIGNMENTS
# ==================================================

AI_MODELS = {

    # 1. IDEA GENERATION
    "idea_generation": {
        "model": "groq_gpt_oss_120b",
        "enabled": True,
    },

    # 2. IDEA SELECTION
    "idea_selection": {
        "model": "gemini_flash_lite",
        "enabled": True,
    },

    # 3. SCIENTIFIC RESEARCH
    "scientific_research": {
        "model": "gemini_flash_lite",
        "enabled": True,
    },

    # 4. SCRIPTWRITING
    "scriptwriting": {
        "model": "groq_gpt_oss_120b",
        "enabled": True,
    },

    # 5. STORYBOARD
    "storyboarding": {
        "model": "gemini_flash_lite",
        "enabled": True,
    },

    # 6. IMAGE GENERATION
    "visual_generation": {
        "model": "flux_schnell",
        "enabled": False,
    },

    # 7. ANIMATION
    "animation": {
        "model": None,
        "tool": "Animation provider",
        "enabled": False,
    },

    # 8. VOICEOVER
    "voiceover": {
        "model": "elevenlabs_tts",
        "enabled": False,
    },

    # 9. VIDEO EDITING
    "video_editing": {
        "model": None,
        "tool": "FFmpeg",
        "enabled": True,
    },

    # 10. QUALITY CONTROL
    "quality_control": {
        "model": "gemini_flash_lite",
        "enabled": True,
    },

    # 11. HUMAN APPROVAL
    "approval": {
        "model": None,
        "tool": "GitHub approval and email notification",
        "enabled": False,
    },

    # 12. PUBLISHING
    "publishing": {
        "model": None,
        "tool": "YouTube Data API",
        "enabled": False,
    },

}

# ==================================================
# 4. FALLBACK CONFIGURATION
# ==================================================

FALLBACKS = {

    "llm": {
        "model": "openrouter_free",
        "enabled": False,
    },

}


# ==================================================
# 5. API ACCESS FUNCTIONS
# ==================================================

def get_stage_config(stage):
    """Return the configuration for a production stage."""

    if stage not in AI_MODELS:
        raise ValueError(f"Unknown production stage: {stage}")

    return AI_MODELS[stage]


def get_model_config(model_name):
    """Return model and provider information."""

    if model_name not in MODELS:
        raise ValueError(f"Unknown model: {model_name}")

    model = MODELS[model_name]
    provider = PROVIDERS[model["provider"]]

    return {
        **model,
        "provider_name": provider["name"],
        "api_key_env": provider["api_key_env"],
        "base_url": provider["base_url"],
    }


def get_api_key(provider_name):
    """Read an API key from the environment."""

    import os

    if provider_name not in PROVIDERS:
        raise ValueError(
            f"Unknown provider: {provider_name}"
        )

    key_name = PROVIDERS[provider_name]["api_key_env"]

    return os.getenv(key_name)


def get_account_id(provider_name):
    """Read a provider account ID when required."""

    import os

    provider = PROVIDERS.get(provider_name)

    if not provider:
        raise ValueError(
            f"Unknown provider: {provider_name}"
        )

    account_env = provider.get("account_id_env")

    if not account_env:
        return None

    return os.getenv(account_env)
