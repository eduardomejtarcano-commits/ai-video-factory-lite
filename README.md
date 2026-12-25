<div align="center">

# AI Video Factory — Lite Edition (`v1.0.1-lite`)

**Free Open-Core GPU Smart Engine & ComfyUI Wan 2.2 TI2V 5B Workflow Generator for Google Colab (L4 & A100).**

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/eduardomejtarcano-commits/ai-video-factory-lite/blob/main/notebooks/00_GPU_Doctor_Lite.ipynb)
[![Certified GPUs](https://img.shields.io/badge/Verified_GPUs-Colab_L4_%26_A100-38BDF8?style=flat-square)](https://deevsaas.gumroad.com)
[![Model License](https://img.shields.io/badge/Wan_2.2-Apache--2.0-22C55E?style=flat-square)](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B)
[![License: MIT](https://img.shields.io/badge/Lite_Code-MIT-A855F7?style=flat-square)](LICENSE)
[![Get PRO 20% OFF](https://img.shields.io/badge/Get_PRO-20%25_OFF_(LAUNCH20)-F59E0B?style=flat-square)](https://deevsaas.gumroad.com/l/sqbvpf?code=LAUNCH20)

<br>

![AI Video Factory PRO Banner](assets/cover_ultimate.png)

</div>

---

## What is AI Video Factory Lite?

**AI Video Factory Lite** is the free, open-source diagnostic & workflow companion to **[AI Video Factory PRO v1.0.1](https://deevsaas.gumroad.com)**.

Use this repository for free to:
- **Detect your GPU/VRAM** (`T4` / `L4` / `A100` / `CPU`) and automatically pick safe Wan 2.2 & SDXL resolution/frame budgets before hitting OOM.
- **Avoid the #1 ComfyUI Wan 2.2 `meta tensor` error:** generates the verified native **ComfyUI `v0.48.0`** API graph (`--disable-all-custom-nodes`) wired to Comfy-Org's official `umt5_xxl_fp8_e4m3fn_scaled.safetensors` (`6.27 GiB`).
- **Run a 2-minute Colab readiness check** with [`00_GPU_Doctor_Lite.ipynb`](notebooks/00_GPU_Doctor_Lite.ipynb).

---

## Verified Real-GPU Benchmarks (PRO v1.0.1)

Every number below was measured on live Google Colab GPUs with real Wan 2.2 TI2V 5B inference (zero mocks):

| GPU Profile | Mode | Native → Exported | ComfyUI Time | Peak VRAM / RAM | Status |
|---|---|---|---|---|---|
| **Colab L4 (24 GB, High-RAM)** | `preview` (49 f, 12 steps) | `480×832` → **`1080×1920`** | **44–63 s / clip** | `22.49 GB` / `32.33 GB` | Verified |
| **Colab A100 (40 GB, High-RAM)** | `prod` (121 f, 20 steps, 5.04 s) | `704×1280` → **`1080×1920`** | **141.8 s / clip** (`5.26 s/it`) | `28.71 GB` / `23.16 GB` | Verified |
| **Runtime-Restart Recovery** | Checkpoint resume (`PID` change) | Exact SHA-256 scene reuse | **0.029 s** (cached rerun) | `0` wasted credits | Verified |

---

## Lite (Free) vs. AI Video Factory PRO v1.0.1

> **Launch Offer (through Jan 8, 2027):** Use code **`LAUNCH20`** for **20% OFF** any PRO edition (already applied in the links below).

| Feature | Lite (This Repo) | [Starter (\$23.20)](https://deevsaas.gumroad.com/l/clmxbb?code=LAUNCH20) | [Professional (\$55.20)](https://deevsaas.gumroad.com/l/sqbvpf?code=LAUNCH20) | [Ultimate (\$103.20)](https://deevsaas.gumroad.com/l/qecdsc?code=LAUNCH20) |
|---|:---:|:---:|:---:|:---:|
| GPU Smart Engine & VRAM Profiles (`T4`/`L4`/`A100`) | Included | Included | Included | Included |
| Native ComfyUI `v0.48.0` Wan 2.2 API Workflow Generator | Sample | Full | Full | Full |
| Autonomous Colab Setup & GPU Doctor Notebook | Lite | Full | Full | Full |
| Full End-to-End Video Pipeline (Script → SDXL → Wan 2.2 → MP4 + SRT) | — | Included | Included | Included |
| Distortion-Free `1080×1920` Vertical & `1280×720` Normalizer | — | Included | Included | Included |
| Checkpoint Crash-Recovery & Credit-Guard Scene Cache | — | Included | Included | Included |
| Studio Presets | — | 1 (`Shorts`) | 4 (`Shorts`, `Cartoon`, `Ads`, `Doc`) | All 5 (`+ Ultimate`) |
| Autonomous Colab Notebooks | 1 | 2 | 3 (incl. `I2V L4/A100`) | All 6 (incl. `Batch` + `QA`) |
| Peak VRAM/RAM/Time Telemetry & Strict Commercial License Guard | — | — | Included | Included |
| Batch Factory & Commercial Release Validation Suite | — | — | — | Included |

*Regular prices: Starter \$29 · Professional \$69 · Ultimate \$129. One-time payment, BYO GPU, zero subscriptions.*

---

## Quickstart (Local or Google Colab)

### Option A — Run in Google Colab (1 click)
Click the **Open in Colab** badge at the top to launch [`notebooks/00_GPU_Doctor_Lite.ipynb`](notebooks/00_GPU_Doctor_Lite.ipynb).

### Option B — Run locally in Python
```bash
pip install -r requirements.txt
python lite_doctor.py
python lite_doctor.py --export-workflow sample_wan22_i2v.json --aspect-ratio 9:16 --quality prod
```

Run the included unit tests:
```bash
pytest -q
```

---

## Requirements & Honest Licensing

- **You bring your own GPU:** Google Colab with GPU access (L4 High-RAM recommended; A100 for `prod` 121-frame clips). Google does not guarantee permanent GPU availability.
- **No weights or GPL software bundled:** ComfyUI (`GPL-3.0`) and model weights install cleanly from their official sources:
  - **Wan 2.2 TI2V 5B:** `Apache-2.0`
  - **UMT5-XXL (`umt5_xxl_fp8_e4m3fn_scaled.safetensors`):** Comfy-Org official release (`Apache-2.0`)
  - **SDXL Base 1.0:** `CreativeML Open RAIL++-M`
- **This Lite repository** is licensed under the [MIT License](LICENSE).
