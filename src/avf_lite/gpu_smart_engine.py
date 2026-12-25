"""GPU Smart Engine (Lite): hardware detection & safe profile selection for Colab T4/L4/A100."""
from __future__ import annotations

import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import yaml


@dataclass
class HardwareProfile:
    profile_id: str
    label: str
    min_vram_gb: float
    max_vram_gb: float
    recommended_budget_gb: float
    colab_units_per_hour: float
    usd_per_hour_est: float
    supported_video_engines: List[str]
    default_resolution: Tuple[int, int]
    i2v_resolution: Tuple[int, int]
    i2v_resolution_prod: Tuple[int, int]
    i2v_frames_preview: int
    i2v_frames_prod: int
    i2v_steps_preview: int
    i2v_steps_prod: int
    batch_recommended: bool
    notes: str = ""


@dataclass
class HardwareReport:
    gpu_name: str
    vram_total_gb: float
    vram_free_gb: float
    cuda_available: bool
    selected_profile: HardwareProfile
    warnings: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "gpu_name": self.gpu_name,
            "vram_total_gb": round(self.vram_total_gb, 2),
            "vram_free_gb": round(self.vram_free_gb, 2),
            "cuda_available": self.cuda_available,
            "profile_id": self.selected_profile.profile_id,
            "profile_label": self.selected_profile.label,
            "recommended_budget_gb": self.selected_profile.recommended_budget_gb,
            "supported_video_engines": list(self.selected_profile.supported_video_engines),
            "i2v_resolution_preview": list(self.selected_profile.i2v_resolution),
            "i2v_resolution_prod": list(self.selected_profile.i2v_resolution_prod),
            "batch_recommended": self.selected_profile.batch_recommended,
            "warnings": list(self.warnings),
        }


class GPUSmartEngine:
    """Detects GPU capabilities, selects safe Wan 2.2 profiles, and warns before OOM."""

    def __init__(self, profiles_path: Optional[Path] = None) -> None:
        if profiles_path is None:
            profiles_path = Path(__file__).resolve().parents[2] / "config" / "gpu_profiles.yaml"
        self.profiles_path = Path(profiles_path)
        self.profiles: Dict[str, HardwareProfile] = self._load_profiles()

    def _load_profiles(self) -> Dict[str, HardwareProfile]:
        raw = yaml.safe_load(self.profiles_path.read_text(encoding="utf-8")) or {}
        out: Dict[str, HardwareProfile] = {}
        for pid, cfg in raw.get("profiles", {}).items():
            res = tuple(cfg.get("default_resolution", [1080, 1920]))
            i2v_res = tuple(cfg.get("i2v_resolution", [480, 832]))
            i2v_prod = tuple(cfg.get("i2v_resolution_prod", i2v_res))
            out[pid] = HardwareProfile(
                profile_id=pid,
                label=cfg["label"],
                min_vram_gb=float(cfg.get("min_vram_gb", 0.0)),
                max_vram_gb=float(cfg.get("max_vram_gb", 999.0)),
                recommended_budget_gb=float(cfg.get("recommended_budget_gb", 0.0)),
                colab_units_per_hour=float(cfg.get("colab_units_per_hour", 0.0)),
                usd_per_hour_est=float(cfg.get("usd_per_hour_est", 0.0)),
                supported_video_engines=list(cfg.get("supported_video_engines", ["none"])),
                default_resolution=(int(res[0]), int(res[1])),
                i2v_resolution=(int(i2v_res[0]), int(i2v_res[1])),
                i2v_resolution_prod=(int(i2v_prod[0]), int(i2v_prod[1])),
                i2v_frames_preview=int(cfg.get("i2v_frames_preview", 49)),
                i2v_frames_prod=int(cfg.get("i2v_frames_prod", 121)),
                i2v_steps_preview=int(cfg.get("i2v_steps_preview", 12)),
                i2v_steps_prod=int(cfg.get("i2v_steps_prod", 20)),
                batch_recommended=bool(cfg.get("batch_recommended", False)),
                notes=cfg.get("notes", ""),
            )
        return out

    @staticmethod
    def _probe_hardware() -> Tuple[str, float, float, bool]:
        try:
            import torch

            if torch.cuda.is_available():
                name = torch.cuda.get_device_name(0)
                total = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
                free_b, _ = torch.cuda.mem_get_info(0)
                return name, total, free_b / (1024 ** 3), True
        except Exception:
            pass

        try:
            res = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-gpu=name,memory.total,memory.free",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
            if res.returncode == 0 and res.stdout.strip():
                parts = [p.strip() for p in res.stdout.strip().splitlines()[0].split(",")]
                if len(parts) >= 3:
                    return parts[0], float(parts[1]) / 1024.0, float(parts[2]) / 1024.0, True
        except Exception:
            pass

        return "CPU (No CUDA GPU detected)", 0.0, 0.0, False

    def select_profile_for_vram(self, vram_gb: float, gpu_name: str = "") -> HardwareProfile:
        upper = gpu_name.upper()
        if "A100" in upper or "H100" in upper or vram_gb >= 35.0:
            return self.profiles["colab_a100"]
        if "L4" in upper or (20.0 <= vram_gb < 35.0):
            return self.profiles["colab_l4"]
        if 8.0 <= vram_gb < 20.0:
            return self.profiles["colab_t4"]
        return self.profiles["cpu_mock"]

    def detect(
        self,
        override_profile: Optional[str] = None,
        simulated_vram_gb: Optional[float] = None,
    ) -> HardwareReport:
        warnings: List[str] = []
        if simulated_vram_gb is not None:
            gpu_name = f"Simulated GPU ({simulated_vram_gb:.1f} GB)"
            vram_total = float(simulated_vram_gb)
            vram_free = float(simulated_vram_gb)
            cuda_ok = simulated_vram_gb >= 8.0
        else:
            gpu_name, vram_total, vram_free, cuda_ok = self._probe_hardware()

        if override_profile:
            if override_profile not in self.profiles:
                raise ValueError(f"Unknown profile: {override_profile}")
            profile = self.profiles[override_profile]
            if cuda_ok and vram_total < profile.min_vram_gb:
                warnings.append(
                    f"Profile '{override_profile}' requires >= {profile.min_vram_gb:.1f} GB VRAM, "
                    f"detected {vram_total:.1f} GB."
                )
        else:
            profile = self.select_profile_for_vram(vram_total, gpu_name)

        if not cuda_ok:
            warnings.append("No CUDA GPU detected: running in CPU validation mode.")
        elif profile.profile_id == "colab_t4":
            warnings.append("T4 (16 GB) is below Wan 2.2 5B requirements; use Colab L4 (24 GB High-RAM) or A100 (40 GB).")

        return HardwareReport(
            gpu_name=gpu_name,
            vram_total_gb=vram_total,
            vram_free_gb=vram_free,
            cuda_available=cuda_ok,
            selected_profile=profile,
            warnings=warnings,
        )

    def check_model_fits(self, required_vram_gb: float, report: HardwareReport) -> Tuple[bool, str]:
        if not report.cuda_available:
            return False, f"Model needs {required_vram_gb:.1f} GB VRAM, but no CUDA GPU is available."
        if report.vram_total_gb < required_vram_gb:
            return False, (
                f"OOM Risk: model requires {required_vram_gb:.1f} GB VRAM, "
                f"detected {report.vram_total_gb:.1f} GB ({report.gpu_name})."
            )
        return True, f"Compatible: {report.vram_total_gb:.1f} GB VRAM >= {required_vram_gb:.1f} GB required."
