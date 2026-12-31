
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
# 4. ANIMATION API PROVIDERS
# ==================================================
#
# IMPORTANT:
# These are integration candidates, NOT ten verified free services.
# Only enable a provider after:
#   1. Confirming image-to-video API access on your account.
#   2. Checking its current free-credit offer and per-second price.
#   3. Testing that the returned video has no visible watermark.
#   4. Checking commercial-use terms for YouTube monetization.
#   5. Creating its adapter in agents/animation_providers/.
#
# The animator expects each enabled provider's adapter to implement:
#   submit_animation(job_payload, provider_config)
#   get_animation_status(job_id, provider_config)
#   download_animation(job_id, provider_config, destination)
#
# Do NOT set watermark_free=True based only on a marketing claim.
# Confirm it with an actual output and the provider's terms first.

ANIMATION_PROVIDERS = [

    {
        "name": "Novita AI - Wan 2.7 Image-to-Video",
        "adapter": "agents.animation_providers.novita",
        "enabled": False,
        "api_key_env": "NOVITA_API_KEY",
        "base_url": "https://api.novita.ai",
        "model_id": "wan2.7-i2v",
        "watermark_free": False,  # Verify before enabling.
        "free_status": "New-account promotional credits may be available; usage is paid after credits.",
    },

    {
        "name": "PiAPI - Hailuo / Luma video",
        "adapter": "agents.animation_providers.piapi",
        "enabled": False,
        "api_key_env": "PIAPI_API_KEY",
        "base_url": "https://api.piapi.ai",
        "model_id": "hailuo",
        "watermark_free": False,  # Verify before enabling.
        "free_status": "New accounts have been advertised with a small signup credit; not free ongoing.",
    },

    {
        "name": "fal.ai - Image-to-Video model APIs",
        "adapter": "agents.animation_providers.fal",
        "enabled": False,
        "api_key_env": "FAL_KEY",
        "base_url": "https://queue.fal.run",
        "model_id": "fal-ai/wan/v2.7/image-to-video",
        "watermark_free": False,  # Verify the selected model/output.
        "free_status": "Prepaid usage; selected models are billed per generated second.",
    },

    {
        "name": "LTX - LTX-2.5 Image-to-Video",
        "adapter": "agents.animation_providers.ltx",
        "enabled": False,
        "api_key_env": "LTX_API_KEY",
        "base_url": "https://api.ltx.io",
        "model_id": "ltx-2-5-fast",
        "watermark_free": False,  # Docs describe an invisible watermark.
        "free_status": "Paid API credits; not a free ongoing API.",
    },

    {
        "name": "Runway API - Wan / video models",
        "adapter": "agents.animation_providers.runway",
        "enabled": False,
        "api_key_env": "RUNWAYML_API_SECRET",
        "base_url": "https://api.dev.runwayml.com",
        "model_id": "wan3",
        "watermark_free": False,  # Verify the exact endpoint and output.
        "free_status": "Requires a funded API balance; pay-per-generation.",
    },

    {
        "name": "Hugging Face Inference Providers",
        "adapter": "agents.animation_providers.huggingface",
        "enabled": False,
        "api_key_env": "HF_TOKEN",
        "base_url": "https://router.huggingface.co",
        "model_id": "SET_A_SUPPORTED_IMAGE_TO_VIDEO_MODEL",
        "watermark_free": False,  # Verify model/provider output terms.
        "free_status": "Current free accounts have no recurring inference-provider credits; paid credits/PRO required.",
    },

    {
        "name": "Replicate - hosted video models",
        "adapter": "agents.animation_providers.replicate",
        "enabled": False,
        "api_key_env": "REPLICATE_API_TOKEN",
        "base_url": "https://api.replicate.com",
        "model_id": "SET_A_SUPPORTED_IMAGE_TO_VIDEO_MODEL",
        "watermark_free": False,  # Verify model license and output.
        "free_status": "Usage-based billing; do not assume free API generations.",
    },

    {
        "name": "Alibaba Cloud Model Studio - Wan",
        "adapter": "agents.animation_providers.dashscope",
        "enabled": False,
        "api_key_env": "DASHSCOPE_API_KEY",
        "base_url": "https://dashscope-intl.aliyuncs.com/api/v1",
        "model_id": "SET_A_CURRENT_WAN_IMAGE_TO_VIDEO_MODEL",
        "watermark_free": False,  # Verify account region, model and output.
        "free_status": "Check region-specific trial credits and current model pricing.",
    },

    {
        "name": "Segmind - hosted video models",
        "adapter": "agents.animation_providers.segmind",
        "enabled": False,
        "api_key_env": "SEGMIND_API_KEY",
        "base_url": "https://api.segmind.com",
        "model_id": "SET_A_SUPPORTED_IMAGE_TO_VIDEO_MODEL",
        "watermark_free": False,  # Verify model terms and output.
        "free_status": "Check current account credits and model-specific pricing.",
    },

    {
        "name": "SiliconFlow - hosted video models",
        "adapter": "agents.animation_providers.siliconflow",
        "enabled": False,
        "api_key_env": "SILICONFLOW_API_KEY",
        "base_url": "https://api.siliconflow.com",
        "model_id": "SET_A_SUPPORTED_IMAGE_TO_VIDEO_MODEL",
        "watermark_free": False,  # Verify image-to-video endpoint availability.
        "free_status": "Check current video-model availability, account credits and pricing.",
    },

]

# ==================================================
# 5. FALLBACK CONFIGURATION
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
