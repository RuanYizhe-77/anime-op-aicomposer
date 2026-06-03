"""Validate Milestone 1 Japanese lyric/objective axes without LLM calls."""

from __future__ import annotations

import json
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from compose.conditions import validate_conditions
from compose.generate import generate
from compose.lyrics import count_mora, lyric_prosody_score, lyric_rhyme_score
from compose.plan import AnimeBrief, validate_plan
from compose.render import DEFAULT_SOUNDFONT, render_midi
from review.objective import objective_score, plan_from_json


OUT_DIR = ROOT / "outputs" / "eval"
SMOKE_DIR = ROOT / "outputs" / "smoke"
PHASE_F_STEEL = ROOT / "outputs" / "phase_f_generator_execution" / "steel_roar_20260601_113604_seed131"


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")


def steel_lyric_plan() -> dict[str, Any]:
    if PHASE_F_STEEL.exists():
        raw = json.loads((PHASE_F_STEEL / "plan.json").read_text())
    else:
        raw = json.loads((ROOT / "outputs" / "smoke" / "stage7_steel_roar_plan.json").read_text())
    raw["lyrics"] = [
        {
            "segment_label": "crushed_pressure",
            "text_japanese": "錆びた空へ拳を上げる",
            "reading_kana": "さびたそらへこぶしをあげる",
            "translation_english": "Raise a fist toward the rusted sky.",
        },
        {
            "segment_label": "crushed_pressure",
            "text_japanese": "まだ消えない胸の火",
            "reading_kana": "まだきえないむねのひ",
            "translation_english": "The fire in my chest has not gone out.",
        },
        {
            "segment_label": "urgent_teamwork",
            "text_japanese": "仲間の声が鋼を叩く",
            "reading_kana": "なかまのこえがはがねをたたく",
            "translation_english": "My friends' voices strike the steel.",
        },
        {
            "segment_label": "urgent_teamwork",
            "text_japanese": "軋む夜を越えて行け",
            "reading_kana": "きしむよるをこえてゆけ",
            "translation_english": "Cross the groaning night.",
        },
        {
            "segment_label": "defiant_launch",
            "text_japanese": "明日を裂いて走れ",
            "reading_kana": "あしたをさいてはしれ",
            "translation_english": "Run, tearing open tomorrow.",
        },
        {
            "segment_label": "defiant_launch",
            "text_japanese": "響け鋼の咆哮",
            "reading_kana": "ひびけはがねのほうこう",
            "translation_english": "Let the roar of steel resound.",
        },
    ]
    return raw


def main() -> None:
    raw_plan = steel_lyric_plan()
    plan_path = OUT_DIR / "vocal_axes_steel_plan_fixture.json"
    write_json(plan_path, raw_plan)

    brief = AnimeBrief(
        title_working=raw_plan.get("source_brief_title", "Steel Roar"),
        genre="shounen battle",
        tone="defiant",
        synopsis="Validation fixture only.",
        main_characters=[],
        emotional_arc_intended="oppressed intro to defiant launch",
    )
    music_plan = validate_plan(raw_plan, brief, require_lyrics=True)
    lyric_counts = [count_mora(line.reading_kana) for line in music_plan.lyrics]

    lyric_mora_by_segment = [
        sum(count_mora(line.reading_kana) for line in music_plan.lyrics if line.segment_label == segment.label)
        for segment in music_plan.arc
    ]
    raw_conditions = {
        "title": "steel_roar_vocal_axes_fixture",
        "mode": music_plan.mode,
        "tempo_bpm": round((music_plan.tempo_range["min"] + music_plan.tempo_range["max"]) / 2),
        "valence": music_plan.valence,
        "arousal": music_plan.arousal,
        "arc": [
            {"label": segment.label, "bars": segment.bars, "arousal": segment.arousal}
            for segment in music_plan.arc
        ],
        "instrumentation_hints": music_plan.instrumentation_hints,
        "lyric_mora_counts": lyric_mora_by_segment,
        "seed": 151,
    }
    conditions = validate_conditions(raw_conditions, music_plan, seed=151)
    conditions_path = OUT_DIR / "vocal_axes_steel_conditions_fixture.json"
    write_json(conditions_path, asdict(conditions))

    scaffold_mid = SMOKE_DIR / "vocal_axes_steel_scaffold.mid"
    scaffold_wav = SMOKE_DIR / "vocal_axes_steel_scaffold.wav"
    generation = generate(conditions, scaffold_mid, backend="scaffold")
    render = render_midi(scaffold_mid, scaffold_wav, DEFAULT_SOUNDFONT)

    objective_plan = plan_from_json(plan_path)
    scaffold_score = objective_score(objective_plan, scaffold_mid, scaffold_wav)
    old_amt_round = PHASE_F_STEEL / "round_01"
    old_amt_score = None
    if (old_amt_round / "candidate.mid").exists():
        old_amt_score = objective_score(
            objective_plan,
            old_amt_round / "candidate.mid",
            old_amt_round / "candidate.wav",
        )

    payload = {
        "plan_fixture": str(plan_path),
        "conditions_fixture": str(conditions_path),
        "lyric_line_mora_counts": lyric_counts,
        "lyric_mora_counts_by_segment": lyric_mora_by_segment,
        "rhyme_score": lyric_rhyme_score(tuple(music_plan.lyrics)),
        "prosody_score": lyric_prosody_score(tuple(music_plan.lyrics)),
        "generated_scaffold": asdict(generation),
        "rendered_scaffold": asdict(render),
        "scaffold_objective": asdict(scaffold_score),
        "phase_f_round_01_objective_with_lyrics": asdict(old_amt_score) if old_amt_score else None,
        "checks": {
            "lyrics_required_validated": True,
            "vocal_subscores_present": all(
                key in scaffold_score.sub_scores
                for key in ("lyric_rhyme", "lyric_prosody", "word_melody_fit", "vocal")
            ),
            "objective_is_deterministic_code_only": True,
        },
    }
    summary_path = OUT_DIR / "vocal_axes_validation.json"
    write_json(summary_path, payload)
    print(
        json.dumps(
            {
                "summary_json": str(summary_path),
                "plan_fixture": str(plan_path),
                "lyric_line_mora_counts": lyric_counts,
                "lyric_mora_counts_by_segment": lyric_mora_by_segment,
                "scaffold_score": scaffold_score.objective_score,
                "scaffold_vocal": scaffold_score.sub_scores.get("vocal"),
                "old_amt_score_with_lyrics": old_amt_score.objective_score if old_amt_score else None,
                "old_amt_vocal": old_amt_score.sub_scores.get("vocal") if old_amt_score else None,
            },
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
