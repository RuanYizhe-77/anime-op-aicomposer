"""Validate the strict objective rubric before running new feedback loops.

This script is pure-code only. It checks the specific failure modes called out
in next_plan.md Phase A and writes a durable JSON evidence artifact.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

from review.objective import (
    MidiFeatures,
    objective_score,
    plan_from_json,
    preset_plan,
    score_narrative_arc,
)


INITIAL_RUNS = {
    "steel_roar": Path("outputs/runs/steel_roar_20260601_024636_seed31"),
    "sunlit_cat": Path("outputs/runs/sunlit_cat_20260601_025956_seed41"),
    "night_fog_detective": Path("outputs/runs/night_fog_detective_20260601_030549_seed51"),
}


def json_default(value: Any) -> Any:
    if hasattr(value, "__dataclass_fields__"):
        return asdict(value)
    if isinstance(value, tuple):
        return list(value)
    raise TypeError(f"cannot serialize {type(value)!r}")


def score_case(name: str, plan_path: Path | None, midi: Path, wav: Path | None, preset: str | None = None) -> dict[str, Any]:
    plan = preset_plan(preset) if preset else plan_from_json(plan_path or Path())
    result = objective_score(plan, midi, wav)
    return {
        "name": name,
        "plan": str(plan_path) if plan_path else f"preset:{preset}",
        "midi": str(midi),
        "wav": str(wav) if wav else None,
        "objective_score": result.objective_score,
        "passed": result.passed,
        "sub_scores": result.sub_scores,
        "features": asdict(result.features),
        "breakdown": list(result.breakdown),
    }


def synthetic_flat_arc_case() -> dict[str, Any]:
    plan = preset_plan("battle")
    base = MidiFeatures(
        ticks_per_beat=480,
        tempo_bpm=156.0,
        total_ticks=9600,
        total_beats=20.0,
        total_seconds=7.7,
        note_count=128,
        melodic_note_count=96,
        drum_note_count=32,
        detected_key="A",
        detected_mode="minor",
        key_confidence=0.8,
        pitch_in_scale_rate=0.9,
        rhythmic_grid_rate=0.95,
        program_numbers=(30, 33, 56),
        segment_arousal=(0.78, 0.78, 0.78),
        segment_note_density=(4.0, 4.0, 4.0),
        segment_velocity=(0.8, 0.8, 0.8),
        segment_rms=(0.8, 0.8, 0.8),
    )
    rising = replace(base, segment_arousal=(-0.15, 0.45, 0.90))
    return {
        "name": "synthetic_flat_vs_rising_arc",
        "target_arc": list(plan.arc),
        "flat_realized_arc": list(base.segment_arousal),
        "flat_narrative_arc_score": score_narrative_arc(base, plan),
        "rising_realized_arc": list(rising.segment_arousal),
        "rising_narrative_arc_score": score_narrative_arc(rising, plan),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate objective rubric v2 behavior.")
    parser.add_argument("--out", type=Path, default=Path("outputs/eval/objective_v2_validation.json"))
    args = parser.parse_args()

    cases = [
        score_case(
            "battle_scaffold_regression_flat_arc",
            None,
            Path("outputs/smoke/stage3_battle.mid"),
            Path("outputs/smoke/stage4_render_battle.wav"),
            preset="battle",
        ),
        score_case(
            "calm_control_scored_as_battle",
            None,
            Path("outputs/smoke/stage5_healing_control.mid"),
            Path("outputs/smoke/stage5_healing_control.wav"),
            preset="battle",
        ),
    ]

    initial_scores = {}
    for label, run_dir in INITIAL_RUNS.items():
        initial_scores[label] = score_case(
            f"{label}_round_00",
            run_dir / "plan.json",
            run_dir / "round_00" / "candidate.mid",
            run_dir / "round_00" / "candidate.wav",
        )

    determinism_a = score_case(
        "determinism_a",
        INITIAL_RUNS["steel_roar"] / "plan.json",
        INITIAL_RUNS["steel_roar"] / "round_00" / "candidate.mid",
        INITIAL_RUNS["steel_roar"] / "round_00" / "candidate.wav",
    )
    determinism_b = score_case(
        "determinism_b",
        INITIAL_RUNS["steel_roar"] / "plan.json",
        INITIAL_RUNS["steel_roar"] / "round_00" / "candidate.mid",
        INITIAL_RUNS["steel_roar"] / "round_00" / "candidate.wav",
    )

    payload = {
        "rubric": "v2_strict_review_rubric",
        "checks": {
            "battle_scaffold_regression_flat_arc": cases[0],
            "calm_control_scored_as_battle": cases[1],
            "flat_arc": synthetic_flat_arc_case(),
            "initial_round_scores": initial_scores,
            "determinism": {
                "a_score": determinism_a["objective_score"],
                "b_score": determinism_b["objective_score"],
                "a_sub_scores": determinism_a["sub_scores"],
                "b_sub_scores": determinism_b["sub_scores"],
                "same": determinism_a["objective_score"] == determinism_b["objective_score"]
                and determinism_a["sub_scores"] == determinism_b["sub_scores"],
            },
        },
        "assessment": {
            "calm_control_has_low_battle_congruence": cases[1]["sub_scores"]["emotional_congruence"] <= 0.35,
            "battle_scaffold_low_score_is_expected": (
                "The old scaffold smoke is not a high-quality matching example under rubric v2; "
                "it has battle tempo/mode but fails arc and hook, so it is retained as a regression case."
            ),
            "flat_arc_low": synthetic_flat_arc_case()["flat_narrative_arc_score"] <= 0.20,
            "synthetic_rising_arc_high": synthetic_flat_arc_case()["rising_narrative_arc_score"] >= 0.95,
            "initial_rounds_below_pass_threshold": all(
                item["objective_score"] < 0.72 for item in initial_scores.values()
            ),
            "deterministic": determinism_a["objective_score"] == determinism_b["objective_score"]
            and determinism_a["sub_scores"] == determinism_b["sub_scores"],
        },
        "expected_behavior": {
            "calm_vs_battle": "calm control must score low on battle emotional congruence",
            "flat_arc": "flat_narrative_arc_score must be low while synthetic perfect rising arc stays high",
            "initial_scores": "should sit below pass threshold with visible headroom for iteration",
            "determinism": "same inputs produce identical score and sub-scores",
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2, default=json_default) + "\n")
    print(json.dumps(payload, indent=2, default=json_default))


if __name__ == "__main__":
    main()
