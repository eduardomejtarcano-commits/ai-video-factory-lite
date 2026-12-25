"""Sample native ComfyUI v0.48.0 Wan 2.2 TI2V 5B API workflow builder (Lite Edition).

Uses Comfy-Org's official umt5_xxl_fp8_e4m3fn_scaled.safetensors text encoder and
requires zero third-party custom nodes (--disable-all-custom-nodes).
"""
from __future__ import annotations

from typing import Any, Dict, Optional, Tuple


DEFAULT_NEGATIVE = (
    "blurry, distorted, deformed, low quality, flickering, jitter, "
    "text, watermark, logo, artifacts, static frozen image"
)


def resolve_dimensions(aspect_ratio: str = "9:16", quality: str = "preview") -> Tuple[int, int, int, int]:
    """Return (width, height, frames, steps) certified for L4 (preview) and A100 (prod)."""
    if aspect_ratio == "16:9":
        w, h = (1280, 704) if quality == "prod" else (832, 480)
    else:
        w, h = (704, 1280) if quality == "prod" else (480, 832)
    frames = 121 if quality == "prod" else 49
    steps = 20 if quality == "prod" else 12
    return w, h, frames, steps


def build_wan22_sample_graph(
    prompt: str,
    negative_prompt: str = DEFAULT_NEGATIVE,
    aspect_ratio: str = "9:16",
    quality: str = "preview",
    seed: int = 42,
    start_image_name: Optional[str] = None,
    filename_prefix: str = "avf_lite_wan22",
    unet_name: str = "wan2.2_ti2v_5B_fp16.safetensors",
    clip_name: str = "umt5_xxl_fp8_e4m3fn_scaled.safetensors",
    vae_name: str = "Wan2_2_VAE_bf16.safetensors",
) -> Dict[str, Any]:
    """Build a native ComfyUI v0.48.0 Wan 2.2 TI2V 5B API prompt graph."""
    width, height, frames, steps = resolve_dimensions(aspect_ratio, quality)

    graph: Dict[str, Any] = {
        "1": {
            "class_type": "UNETLoader",
            "inputs": {"unet_name": unet_name, "weight_dtype": "default"},
        },
        "2": {
            "class_type": "CLIPLoader",
            "inputs": {"clip_name": clip_name, "type": "wan", "device": "default"},
        },
        "3": {
            "class_type": "VAELoader",
            "inputs": {"vae_name": vae_name},
        },
        "4": {
            "class_type": "CLIPTextEncode",
            "inputs": {"text": prompt, "clip": ["2", 0]},
        },
        "5": {
            "class_type": "CLIPTextEncode",
            "inputs": {"text": negative_prompt, "clip": ["2", 0]},
        },
        "6": {
            "class_type": "ModelSamplingSD3",
            "inputs": {"model": ["1", 0], "shift": 8.0},
        },
        "8": {
            "class_type": "Wan22ImageToVideoLatent",
            "inputs": {
                "vae": ["3", 0],
                "width": width,
                "height": height,
                "length": frames,
                "batch_size": 1,
            },
        },
        "9": {
            "class_type": "KSampler",
            "inputs": {
                "model": ["6", 0],
                "positive": ["4", 0],
                "negative": ["5", 0],
                "latent_image": ["8", 0],
                "seed": int(seed),
                "steps": steps,
                "cfg": 5.0,
                "sampler_name": "uni_pc",
                "scheduler": "simple",
                "denoise": 1.0,
            },
        },
        "10": {
            "class_type": "VAEDecode",
            "inputs": {"samples": ["9", 0], "vae": ["3", 0]},
        },
        "11": {
            "class_type": "CreateVideo",
            "inputs": {"images": ["10", 0], "fps": 24.0},
        },
        "12": {
            "class_type": "SaveVideo",
            "inputs": {
                "video": ["11", 0],
                "filename_prefix": filename_prefix,
                "format": "mp4",
                "codec": "h264",
            },
        },
    }

    if start_image_name:
        graph["7"] = {"class_type": "LoadImage", "inputs": {"image": start_image_name}}
        graph["8"]["inputs"]["start_image"] = ["7", 0]

    return graph
