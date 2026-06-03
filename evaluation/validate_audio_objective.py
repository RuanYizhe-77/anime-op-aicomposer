"""Validate the audio objective reviewer on synthetic local WAVs.

No model output and no copyrighted audio are used here. The fixtures are simple
procedural sine/click signals designed to test the reviewer mechanics.
"""

from __future__ import annotations

import json
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np
import soundfile as sf

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from review.objective import ObjectivePlan, audio_objective_score, json_default


OUT_ROOT = Path("outputs/audio_objective_validation")
SR = 48_000
NOTE_HZ = {
    "C4": 261.63,
    "D4": 293.66,
    "E4": 329.63,
    "G4": 392.00,
    "A4": 440.00,
    "C5": 523.25,
}


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=json_default) + "\n", encoding="utf-8")


def tone(freq: float, length: int, amp: float) -> np.ndarray:
    t = np.arange(length, dtype=np.float64) / SR
    env = np.minimum(1.0, np.arange(length) / max(1, length * 0.05))
    env *= np.minimum(1.0, np.arange(length)[::-1] / max(1, length * 0.08))
    return amp * env * np.sin(2.0 * np.pi * freq * t)


def beat_click(length: int, bpm: int, amp: float) -> np.ndarray:
    audio = np.zeros(length, dtype=np.float64)
    interval = int(round(SR * 60.0 / bpm))
    click_len = int(0.035 * SR)
    shape = np.exp(-np.linspace(0, 7, click_len))
    for start in range(0, length - click_len, interval):
        audio[start : start + click_len] += amp * shape
    return audio


def synth_phrase(notes: list[str], seconds: float, amp: float) -> np.ndarray:
    length = int(round(seconds * SR))
    audio = np.zeros(length, dtype=np.float64)
    note_len = max(1, length // len(notes))
    for idx, note in enumerate(notes):
        start = idx * note_len
        end = length if idx == len(notes) - 1 else min(length, start + note_len)
        audio[start:end] += tone(NOTE_HZ[note], end - start, amp)
    return audio


def synth_structured(path: Path, flat: bool = False, clipped: bool = False) -> None:
    motif = ["C4", "E4", "G4", "C5", "G4", "E4", "D4", "C4"]
    verse = ["C4", "D4", "E4", "G4", "E4", "D4", "C4", "D4"]
    amps = [0.25, 0.35, 0.55, 0.92, 0.35]
    if flat:
        amps = [0.55] * 5
    parts = [
        synth_phrase(motif, 4.0, amps[0]),
        synth_phrase(verse, 4.0, amps[1]),
        synth_phrase(["D4", "E4", "G4", "A4", "G4", "E4", "G4", "A4"], 4.0, amps[2]),
        synth_phrase(motif, 4.0, amps[3]),
        synth_phrase(["G4", "E4", "D4", "C4", "D4", "C4", "C4", "C4"], 4.0, amps[4]),
    ]
    audio = np.concatenate(parts)
    audio += beat_click(len(audio), 150, 0.10 if not flat else 0.08)
    if clipped:
        audio = np.sign(audio) * 1.2
    else:
        peak = max(1e-9, float(np.max(np.abs(audio))))
        audio = audio * min(0.95 / peak, 1.0)
    stereo = np.stack([audio, audio], axis=1)
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(path, stereo, SR)


def battle_plan() -> ObjectivePlan:
    return ObjectivePlan(
        title="synthetic battle audio validation",
        mode="major",
        tempo_min=135,
        tempo_max=165,
        arc=(0.25, 0.35, 0.55, 0.95, 0.35),
        instrumentation_hints=("audio",),
        segment_labels=("intro", "verse", "pre_chorus", "chorus", "outro"),
    )


def main() -> None:
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    cases = {
        "structured_rising": {"flat": False, "clipped": False},
        "flat_energy": {"flat": True, "clipped": False},
        "clipped_artifact": {"flat": False, "clipped": True},
    }
    plan = battle_plan()
    results = {}
    for name, kwargs in cases.items():
        wav = OUT_ROOT / f"{name}.wav"
        synth_structured(wav, **kwargs)
        result = audio_objective_score(plan, wav)
        payload = asdict(result)
        write_json(OUT_ROOT / f"{name}.objective.json", payload)
        results[name] = payload

    checks = {
        "structured_arc_above_flat": (
            results["structured_rising"]["objective"]["arc"]["score"]
            > results["flat_energy"]["objective"]["arc"]["score"] + 0.20
        ),
        "flat_arc_low": results["flat_energy"]["objective"]["arc"]["score"] < 0.40,
        "clipping_detected": results["clipped_artifact"]["objective"]["soundness"]["artifacts"] is True,
        "structured_chorus_peak": results["structured_rising"]["objective"]["arc"]["chorus_is_peak"] is True,
    }
    summary = {
        "plan": asdict(plan),
        "results": {
            name: {
                "objective_score": payload["objective"]["objective_score"],
                "arc": payload["objective"]["arc"]["score"],
                "hook": payload["objective"]["hook"]["score"],
                "soundness": payload["objective"]["soundness"]["score"],
                "wav": str(OUT_ROOT / f"{name}.wav"),
            }
            for name, payload in results.items()
        },
        "checks": checks,
        "passed": all(checks.values()),
    }
    write_json(OUT_ROOT / "summary.json", summary)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    if not summary["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
