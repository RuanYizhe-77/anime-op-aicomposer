"""ACE-Step audio backend for AI Composer.

This module is the live `generate(conditions) -> AUDIO` implementation. It
keeps ACE-Step behind the same generator seam as the retired symbolic backends,
but it returns full-song WAV candidates instead of MIDI.
"""

from __future__ import annotations

import json
import os
import shutil
import socket
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[1]
ACE_REPO = REPO_ROOT / "external" / "ACE-Step-1.5"
_MODEL_DIR = Path(os.environ.get("MODEL_DIR", "models"))
DEFAULT_CHECKPOINTS_DIR = _MODEL_DIR / "acestep_checkpoints"
DEFAULT_HF_HOME = str(_MODEL_DIR / "hf_cache")

_DIT_CACHE: dict[tuple[str, str], Any] = {}
_LM_CACHE: dict[tuple[str, str], Any] = {}


@dataclass(frozen=True)
class AudioGenerationConditions:
    """ACE-Step input controls for one gacha batch."""

    brief_id: str
    title: str
    caption: str
    lyrics: str
    bpm: int
    keyscale: str
    duration_sec: float
    mode: str
    target_arc: tuple[float, ...]
    segment_labels: tuple[str, ...]
    lyric_strategy: str = "text"
    lyric_strategy_note: str = ""
    seed: int = 0
    batch_size: int = 4
    model_variant: str = "turbo"
    config_path: str = "acestep-v15-turbo"
    inference_steps: int = 8
    guidance_scale: float = 1.0
    thinking: bool = False
    lm_model_path: str = ""
    use_cot_metas: bool = False
    use_cot_caption: bool = False
    use_cot_language: bool = False
    lm_temperature: float = 0.85
    lm_cfg_scale: float = 2.0
    lm_top_k: int = 0
    lm_top_p: float = 0.9
    shift: float = 1.0
    dcw_enabled: bool = True
    ace_control_selector: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class AudioSummary:
    """Machine-readable summary for generated ACE-Step audio."""

    output_dir: str
    title: str
    brief_id: str
    model_variant: str
    config_path: str
    batch_size: int
    effective_batch_size: int
    seed: int
    seeds: tuple[int, ...]
    duration_sec: float
    bpm: int
    keyscale: str
    success: bool
    error: str | None
    status_message: str
    elapsed_sec: float
    sec_per_song: float
    wav_paths: tuple[str, ...]
    runtime: dict[str, Any]


def _ensure_runtime_paths() -> None:
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    if str(ACE_REPO) not in sys.path:
        sys.path.insert(0, str(ACE_REPO))
    os.environ.setdefault("HF_HOME", DEFAULT_HF_HOME)
    os.environ.setdefault("HF_HUB_CACHE", f"{DEFAULT_HF_HOME}/hub")
    os.environ.setdefault("TRANSFORMERS_CACHE", os.environ["HF_HUB_CACHE"])
    os.environ.setdefault("ACESTEP_CHECKPOINTS_DIR", str(DEFAULT_CHECKPOINTS_DIR))
    os.environ.setdefault("ACESTEP_DISABLE_TQDM", "1")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")


def sanitize_json(value: Any) -> Any:
    _ensure_runtime_paths()
    import numpy as np
    import torch

    if isinstance(value, torch.Tensor):
        return {
            "tensor_shape": list(value.shape),
            "dtype": str(value.dtype),
            "device": str(value.device),
        }
    if isinstance(value, np.ndarray):
        return {"array_shape": list(value.shape), "dtype": str(value.dtype)}
    if isinstance(value, dict):
        return {str(key): sanitize_json(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [sanitize_json(item) for item in value]
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    return value


def nvidia_smi_snapshot() -> list[dict[str, str]]:
    query = "index,name,memory.used,memory.total,utilization.gpu,temperature.gpu,power.draw"
    try:
        proc = subprocess.run(
            ["nvidia-smi", f"--query-gpu={query}", "--format=csv,noheader,nounits"],
            check=True,
            capture_output=True,
            text=True,
        )
    except Exception as exc:  # noqa: BLE001 - telemetry should not stop generation.
        return [{"error": repr(exc)}]
    keys = query.split(",")
    rows = []
    for line in proc.stdout.strip().splitlines():
        values = [part.strip() for part in line.split(",")]
        rows.append(dict(zip(keys, values, strict=False)))
    return rows


def cuda_snapshot(prefix: str) -> dict[str, Any]:
    _ensure_runtime_paths()
    import torch

    payload: dict[str, Any] = {f"{prefix}_cuda_available": torch.cuda.is_available()}
    if not torch.cuda.is_available():
        return payload
    free, total = torch.cuda.mem_get_info()
    payload.update(
        {
            f"{prefix}_device_name": torch.cuda.get_device_name(0),
            f"{prefix}_capability": list(torch.cuda.get_device_capability(0)),
            f"{prefix}_bf16_supported": bool(torch.cuda.is_bf16_supported()),
            f"{prefix}_mem_free_bytes": int(free),
            f"{prefix}_mem_total_bytes": int(total),
            f"{prefix}_max_memory_allocated_bytes": int(torch.cuda.max_memory_allocated()),
            f"{prefix}_max_memory_reserved_bytes": int(torch.cuda.max_memory_reserved()),
        }
    )
    return payload


def _checkpoint_dir() -> Path:
    return Path(os.environ.get("ACESTEP_CHECKPOINTS_DIR", str(DEFAULT_CHECKPOINTS_DIR)))


def _init_dit(config_path: str) -> tuple[Any, dict[str, Any]]:
    _ensure_runtime_paths()
    from acestep.handler import AceStepHandler

    cache_key = (config_path, os.environ.get("CUDA_VISIBLE_DEVICES", ""))
    if cache_key in _DIT_CACHE:
        return _DIT_CACHE[cache_key], {"init_cached": True, "handler_dtype": str(getattr(_DIT_CACHE[cache_key], "dtype", ""))}

    handler = AceStepHandler()
    runtime = {
        "init_cached": False,
        "config_path": config_path,
        "hostname": socket.gethostname(),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "slurm_node_list": os.environ.get("SLURM_JOB_NODELIST"),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "checkpoints_dir": str(_checkpoint_dir()),
        "hf_home": os.environ.get("HF_HOME"),
        "nvidia_smi_before_init": nvidia_smi_snapshot(),
        **cuda_snapshot("before_init"),
    }
    start = time.time()
    status, ok = handler.initialize_service(
        project_root=str(ACE_REPO),
        config_path=config_path,
        device="cuda",
        use_flash_attention=False,
        compile_model=False,
        offload_to_cpu=False,
        offload_dit_to_cpu=False,
        quantization=None,
        prefer_source="huggingface",
        use_mlx_dit=False,
    )
    runtime.update(
        {
            "init_elapsed_sec": round(time.time() - start, 3),
            "init_status": status,
            "init_ok": bool(ok),
            "handler_dtype": str(getattr(handler, "dtype", "")),
            "attention": getattr(getattr(handler, "config", None), "_attn_implementation", None),
            "nvidia_smi_after_init": nvidia_smi_snapshot(),
            **cuda_snapshot("after_init"),
        }
    )
    if not ok:
        raise RuntimeError(status)
    _DIT_CACHE[cache_key] = handler
    return handler, runtime


def _init_lm(conditions: AudioGenerationConditions) -> tuple[Any, dict[str, Any]]:
    _ensure_runtime_paths()
    import torch
    from acestep.llm_inference import LLMHandler

    if not conditions.thinking:
        return LLMHandler(), {"lm_initialized": False}
    cache_key = (conditions.lm_model_path, os.environ.get("CUDA_VISIBLE_DEVICES", ""))
    if cache_key in _LM_CACHE:
        return _LM_CACHE[cache_key], {"lm_initialized": True, "lm_cached": True, "lm_model_path": conditions.lm_model_path}

    handler = LLMHandler()
    start = time.time()
    status, ok = handler.initialize(
        checkpoint_dir=str(_checkpoint_dir()),
        lm_model_path=conditions.lm_model_path,
        backend="pt",
        device="cuda",
        offload_to_cpu=False,
        dtype=torch.bfloat16,
    )
    runtime = {
        "lm_initialized": bool(ok),
        "lm_cached": False,
        "lm_init_elapsed_sec": round(time.time() - start, 3),
        "lm_init_status": status,
        "lm_model_path": conditions.lm_model_path,
        "lm_backend": "pt",
        "lm_dtype": str(getattr(handler, "dtype", "")),
        "nvidia_smi_after_lm_init": nvidia_smi_snapshot(),
        **cuda_snapshot("after_lm_init"),
    }
    if not ok:
        raise RuntimeError(status)
    _LM_CACHE[cache_key] = handler
    return handler, runtime


def _target_dir(out_path: str | Path) -> Path:
    path = Path(out_path)
    if path.suffix.lower() == ".wav":
        return path.parent
    return path


def validate_audio_conditions(conditions: AudioGenerationConditions) -> None:
    if not conditions.caption.strip():
        raise ValueError("audio conditions require a caption")
    if not conditions.lyrics.strip():
        raise ValueError("audio conditions require Japanese lyrics")
    if not 40 <= conditions.bpm <= 220:
        raise ValueError("audio conditions bpm must be between 40 and 220")
    if not 30 <= conditions.duration_sec <= 120:
        raise ValueError("audio duration must stay within 30-120 seconds")
    if conditions.batch_size < 1:
        raise ValueError("batch_size must be >= 1")


def copy_audio_files(result: Any, out_dir: Path, exact_wav_path: Path | None = None) -> tuple[str, ...]:
    wavs: list[str] = []
    for idx, audio_meta in enumerate(result.audios):
        source = Path(audio_meta.get("path", ""))
        if not source.exists():
            continue
        target = exact_wav_path if exact_wav_path is not None and idx == 0 else out_dir / f"candidate_{idx:02d}.wav"
        shutil.copy2(source, target)
        wavs.append(str(target))
    return tuple(wavs)


def generate_acestep(conditions: AudioGenerationConditions, out_path: str | Path) -> AudioSummary:
    """Generate one ACE-Step gacha batch and return WAV candidates."""

    validate_audio_conditions(conditions)
    _ensure_runtime_paths()
    import torch
    from acestep.inference import GenerationConfig, GenerationParams, generate_music

    out_dir = _target_dir(out_path)
    exact_wav_path = Path(out_path) if Path(out_path).suffix.lower() == ".wav" and conditions.batch_size == 1 else None
    out_dir.mkdir(parents=True, exist_ok=True)
    write_json(
        out_dir / "input.json",
        {
            "conditions": asdict(conditions),
            "runtime": {
                "hostname": socket.gethostname(),
                "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
                "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            },
        },
    )

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    dit_handler, dit_runtime = _init_dit(conditions.config_path)
    lm_handler, lm_runtime = _init_lm(conditions)
    seeds = tuple(conditions.seed + idx for idx in range(conditions.batch_size))
    params = GenerationParams(
        caption=conditions.caption,
        lyrics=conditions.lyrics,
        instrumental=False,
        bpm=conditions.bpm,
        keyscale=conditions.keyscale,
        vocal_language="ja",
        duration=conditions.duration_sec,
        inference_steps=conditions.inference_steps,
        guidance_scale=conditions.guidance_scale,
        seed=conditions.seed,
        thinking=conditions.thinking,
        lm_temperature=conditions.lm_temperature,
        lm_cfg_scale=conditions.lm_cfg_scale,
        lm_top_k=conditions.lm_top_k,
        lm_top_p=conditions.lm_top_p,
        use_cot_metas=conditions.use_cot_metas,
        use_cot_caption=conditions.use_cot_caption,
        use_cot_language=conditions.use_cot_language,
        enable_normalization=True,
        normalization_db=-1.0,
        dcw_enabled=conditions.dcw_enabled,
        shift=conditions.shift,
    )
    config = GenerationConfig(
        batch_size=conditions.batch_size,
        use_random_seed=False,
        seeds=list(seeds),
        allow_lm_batch=conditions.thinking and conditions.batch_size > 1,
        lm_batch_chunk_size=conditions.batch_size,
        audio_format="wav",
    )
    raw_dir = out_dir / f"raw_batch_{conditions.batch_size}"
    start = time.time()
    result = generate_music(dit_handler, lm_handler, params, config, save_dir=str(raw_dir))
    elapsed = time.time() - start
    wav_paths = copy_audio_files(result, out_dir, exact_wav_path=exact_wav_path) if result.success else ()
    runtime = {
        **dit_runtime,
        **lm_runtime,
        "nvidia_smi_after_generate": nvidia_smi_snapshot(),
        **cuda_snapshot("after_generate"),
        "extra_outputs": sanitize_json(result.extra_outputs),
    }
    summary = AudioSummary(
        output_dir=str(out_dir),
        title=conditions.title,
        brief_id=conditions.brief_id,
        model_variant=conditions.model_variant,
        config_path=conditions.config_path,
        batch_size=conditions.batch_size,
        effective_batch_size=len(wav_paths),
        seed=conditions.seed,
        seeds=seeds,
        duration_sec=conditions.duration_sec,
        bpm=conditions.bpm,
        keyscale=conditions.keyscale,
        success=bool(result.success and wav_paths),
        error=result.error,
        status_message=result.status_message,
        elapsed_sec=round(elapsed, 3),
        sec_per_song=round(elapsed / max(1, len(wav_paths)), 3),
        wav_paths=wav_paths,
        runtime=runtime,
    )
    write_json(out_dir / "generation_summary.json", asdict(summary))
    return summary
