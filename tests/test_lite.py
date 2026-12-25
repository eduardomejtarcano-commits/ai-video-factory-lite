"""Unit tests for AI Video Factory Lite Edition."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from avf_lite.comfy_wan22_sample import build_wan22_sample_graph
from avf_lite.gpu_smart_engine import GPUSmartEngine


def test_gpu_profile_selection() -> None:
    engine = GPUSmartEngine()
    assert engine.detect(simulated_vram_gb=0.0).selected_profile.profile_id == "cpu_mock"
    assert engine.detect(simulated_vram_gb=15.0).selected_profile.profile_id == "colab_t4"
    assert engine.detect(simulated_vram_gb=24.0).selected_profile.profile_id == "colab_l4"
    assert engine.detect(simulated_vram_gb=40.0).selected_profile.profile_id == "colab_a100"


def test_model_fit_checks() -> None:
    engine = GPUSmartEngine()
    l4 = engine.detect(simulated_vram_gb=24.0)
    a100 = engine.detect(simulated_vram_gb=40.0)
    assert engine.check_model_fits(20.0, l4)[0] is True
    assert engine.check_model_fits(29.0, l4)[0] is False
    assert engine.check_model_fits(29.0, a100)[0] is True


def test_wan22_sample_graph_structure() -> None:
    g_t2v = build_wan22_sample_graph("test prompt", aspect_ratio="9:16", quality="preview")
    assert len(g_t2v) == 11
    assert g_t2v["2"]["inputs"]["clip_name"] == "umt5_xxl_fp8_e4m3fn_scaled.safetensors"
    assert g_t2v["8"]["inputs"]["width"] == 480
    assert g_t2v["8"]["inputs"]["height"] == 832
    assert g_t2v["8"]["inputs"]["length"] == 49

    g_i2v = build_wan22_sample_graph("test prompt", aspect_ratio="9:16", quality="prod", start_image_name="ref.png")
    assert len(g_i2v) == 12
    assert g_i2v["7"]["class_type"] == "LoadImage"
    assert g_i2v["8"]["inputs"]["width"] == 704
    assert g_i2v["8"]["inputs"]["height"] == 1280
    assert g_i2v["8"]["inputs"]["length"] == 121
    json.dumps(g_i2v)
