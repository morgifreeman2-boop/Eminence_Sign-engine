"""
Cloudflare Flux Connector
Generates storyboard images using Cloudflare Workers AI.
"""

import os
import json
import base64
import urllib.request
import urllib.error
from pathlib import Path


MODEL_ID = "@cf/black-forest-labs/flux-1-schnell"

BASE_URL = "https://api.cloudflare.com/client/v4/accounts"


class CloudflareFluxError(RuntimeError):
    pass


def generate_image(prompt, output_path, steps=4, seed=None):
    """Generate one image and save it to output_path."""

    token = os.getenv("CLOUDFLARE_API_TOKEN")
    account_id = os.getenv("CLOUDFLARE_ACCOUNT_ID")

    if not token:
        raise CloudflareFluxError(
            "CLOUDFLARE_API_TOKEN is missing."
        )

    if not account_id:
        raise CloudflareFluxError(
            "CLOUDFLARE_ACCOUNT_ID is missing."
        )

    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("Image prompt cannot be empty.")

    if not 1 <= steps <= 8:
        raise ValueError("Flux steps must be between 1 and 8.")

    url = (
        f"{BASE_URL}/{account_id}/ai/run/{MODEL_ID}"
    )

    payload = {
        "prompt": prompt.strip(),
        "steps": steps,
    }

    if seed is not None:
        payload["seed"] = seed

    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
        },
        method="POST",
    )

    try:
        with urllib.request.urlopen(
            request,
            timeout=180,
        ) as response:
            response_data = response.read()

    except urllib.error.HTTPError as exc:
        details = exc.read().decode(
            "utf-8", errors="replace"
        )

        raise CloudflareFluxError(
            f"Cloudflare API error {exc.code}: {details[:1000]}"
        ) from exc

    except urllib.error.URLError as exc:
        raise CloudflareFluxError(
            f"Cloudflare connection failed: {exc}"
        ) from exc

    try:
        result = json.loads(response_data)

        if result.get("success") is False:
            raise CloudflareFluxError(
                f"Cloudflare rejected the request: "
                f"{result.get('errors', result)}"
            )

        image_data = result["result"]["image"]

        image_bytes = base64.b64decode(
            image_data,
            validate=True,
        )

    except CloudflareFluxError:
        raise

    except Exception as exc:
        raise CloudflareFluxError(
            "Cloudflare returned an unexpected image response."
        ) from exc

    output_path = Path(output_path)
    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_path.write_bytes(image_bytes)

    if output_path.stat().st_size == 0:
        raise CloudflareFluxError(
            "Generated image file is empty."
        )

    return {
        "file": str(output_path),
        "size_bytes": output_path.stat().st_size,
        "model": MODEL_ID,
        "status": "success",
    }
