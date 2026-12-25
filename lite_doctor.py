#!/usr/bin/env python3
"""AI Video Factory Lite — GPU Doctor & Wan 2.2 ComfyUI Sample CLI."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from avf_lite import __version__
from avf_lite.comfy_wan22_sample import build_wan22_sample_graph
from avf_lite.gpu_smart_engine import GPUSmartEngine


def main() -> int:
    parser = argparse.ArgumentParser(
        description="AI Video Factory Lite — GPU/VRAM Doctor & Wan 2.2 ComfyUI Workflow Generator"
    )
    parser.add_argument("--simulated-vram", type=float, default=None, help="Simulate VRAM in GB (e.g. 24 or 40)")
    parser.add_argument("--json", action="store_true", help="Print GPU report as JSON")
    parser.add_argument("--export-workflow", type=str, default=None, help="Export sample ComfyUI API JSON to path")
    parser.add_argument("--aspect-ratio", choices=["9:16", "16:9"], default="9:16")
    parser.add_argument("--quality", choices=["preview", "prod"], default="preview")
    parser.add_argument(
        "--prompt",
        type=str,
        default="Luxury matte black glass perfume bottle on dark stone pedestal, warm studio lighting, subtle mist.",
    )
    parser.add_argument("--start-image", type=str, default=None, help="Optional ComfyUI input image filename")
    args = parser.parse_args()

    engine = GPUSmartEngine()
    report = engine.detect(simulated_vram_gb=args.simulated_vram)
    fits_l4, msg_l4 = engine.check_model_fits(20.0, report)
    fits_prod, msg_prod = engine.check_model_fits(29.0, report)

    payload = {
        "edition": f"AI Video Factory Lite ({__version__})",
        "hardware": report.to_dict(),
        "wan22_preview_check": {"fits": fits_l4, "message": msg_l4},
        "wan22_prod_121f_check": {"fits": fits_prod, "message": msg_prod},
        "pro_upgrade_url": "https://deevsaas.gumroad.com/l/sqbvpf?code=LAUNCH20",
    }

    if args.export_workflow:
        graph = build_wan22_sample_graph(
            prompt=args.prompt,
            aspect_ratio=args.aspect_ratio,
            quality=args.quality,
            start_image_name=args.start_image,
        )
        out = Path(args.export_workflow)
        out.write_text(json.dumps(graph, indent=2), encoding="utf-8")
        payload["exported_workflow"] = str(out.resolve())

    if args.json:
        print(json.dumps(payload, indent=2))
    else:
        print(f"=== AI Video Factory Lite ({__version__}) — GPU Doctor ===")
        print(f"GPU:            {report.gpu_name}")
        print(f"VRAM:           {report.vram_total_gb:.2f} GB total / {report.vram_free_gb:.2f} GB free")
        print(f"Profile:        {report.selected_profile.profile_id} ({report.selected_profile.label})")
        print(f"Wan 2.2 49f:    {msg_l4}")
        print(f"Wan 2.2 121f:   {msg_prod}")
        if report.warnings:
            print("Warnings:")
            for w in report.warnings:
                print(f"  - {w}")
        if args.export_workflow:
            print(f"Workflow saved: {args.export_workflow}")
        print("\nFull pipeline (5 presets, crash recovery, 1080x1920 export, batch):")
        print("  https://deevsaas.gumroad.com (20% OFF with code LAUNCH20)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
