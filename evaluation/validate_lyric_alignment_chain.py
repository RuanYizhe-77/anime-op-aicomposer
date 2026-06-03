"""Validate Demucs/VAD/Whisper lyric-adherence on one saved candidate."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from compose.lyrics import LyricLine
from review.lyric_alignment import run_lyric_alignment, score_text_alignment
from review.objective import ObjectivePlan, audio_objective_score, json_default


def load_plan(path: Path) -> ObjectivePlan:
    raw = json.loads(path.read_text(encoding="utf-8"))
    lyrics = tuple(
        LyricLine(
            segment_label=str(item.get("segment_label", "")),
            text_japanese=str(item.get("text_japanese", item.get("text", ""))),
            reading_kana=str(item.get("reading_kana", item.get("kana", ""))),
            translation_english=str(item.get("translation_english", "")),
        )
        for item in raw.get("lyrics", [])
        if isinstance(item, dict)
    )
    arc = tuple(float(item.get("arousal", 0.5)) for item in raw.get("arc", []) if isinstance(item, dict))
    labels = tuple(str(item.get("label", f"segment_{idx + 1}")) for idx, item in enumerate(raw.get("arc", [])) if isinstance(item, dict))
    bars = tuple(int(item.get("bars", 4)) for item in raw.get("arc", []) if isinstance(item, dict))
    tempo = raw.get("tempo_range", {})
    return ObjectivePlan(
        title=str(raw.get("title", path.stem)),
        mode=str(raw.get("mode", "ambiguous")),
        tempo_min=float(tempo.get("min", 60)),
        tempo_max=float(tempo.get("max", 180)),
        arc=arc or (0.25, 0.55, 0.80),
        instrumentation_hints=tuple(str(item) for item in raw.get("instrumentation_hints", [])),
        segment_labels=labels,
        segment_bars=bars,
        lyrics=lyrics,
    )


def wrong_lyrics(lines: tuple[LyricLine, ...]) -> tuple[LyricLine, ...]:
    wrong_texts = (
        ("星の海で笑う", "ほしのうみでわらう"),
        ("遠い朝に花が咲く", "とおいあさにはながさく"),
        ("青い風だけを抱いて", "あおいかぜだけをだいて"),
        ("名前のない夢を見る", "なまえのないゆめをみる"),
    )
    out = []
    for idx, line in enumerate(lines):
        text, reading = wrong_texts[idx % len(wrong_texts)]
        out.append(LyricLine(line.segment_label, text, reading, "deliberately wrong validation lyric"))
    return tuple(out)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run fixed-tool lyric alignment validation.")
    parser.add_argument("--wav", type=Path, required=True)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--demucs-device", default="cuda")
    parser.add_argument("--whisper-device", default="cuda")
    parser.add_argument("--whisper-compute-type", default="float16")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    plan = load_plan(args.plan)
    args.out.mkdir(parents=True, exist_ok=True)
    alignment = run_lyric_alignment(
        wav_path=args.wav,
        target_lines=plan.lyrics,
        work_dir=args.out / "true_target",
        demucs_device=args.demucs_device,
        whisper_device=args.whisper_device,
        whisper_compute_type=args.whisper_compute_type,
        fail_soft=True,
    )
    transcript = str(alignment.get("transcript_text") or "")
    true_objective = audio_objective_score(plan, args.wav, transcript_text=transcript)
    wrong_plan = ObjectivePlan(
        title=plan.title,
        mode=plan.mode,
        tempo_min=plan.tempo_min,
        tempo_max=plan.tempo_max,
        arc=plan.arc,
        instrumentation_hints=plan.instrumentation_hints,
        segment_labels=plan.segment_labels,
        segment_bars=plan.segment_bars,
        lyrics=wrong_lyrics(plan.lyrics),
    )
    wrong_alignment = score_text_alignment(wrong_plan.lyrics, transcript)
    wrong_objective = audio_objective_score(wrong_plan, args.wav, transcript_text=transcript)
    wrong_transcript = "".join(line.text_japanese for line in wrong_plan.lyrics)
    wrong_transcript_alignment = score_text_alignment(plan.lyrics, wrong_transcript)
    wrong_transcript_objective = audio_objective_score(plan, args.wav, transcript_text=wrong_transcript)
    payload: dict[str, Any] = {
        "wav": str(args.wav),
        "plan": str(args.plan),
        "transcript_text": transcript,
        "alignment_pipeline_ok": alignment.get("ok"),
        "true_alignment": alignment.get("alignment", {}),
        "true_vocal": true_objective.objective["vocal"],
        "true_objective_score": true_objective.objective["objective_score"],
        "wrong_alignment": wrong_alignment,
        "wrong_vocal": wrong_objective.objective["vocal"],
        "wrong_objective_score": wrong_objective.objective["objective_score"],
        "wrong_transcript_same_target_alignment": wrong_transcript_alignment,
        "wrong_transcript_same_target_vocal": wrong_transcript_objective.objective["vocal"],
        "wrong_transcript_same_target_objective_score": wrong_transcript_objective.objective["objective_score"],
        "expected": "true lyric_adherence should be non-zero when ASR finds matching text; deliberately wrong lyrics should score lower.",
        "full_alignment_report": alignment,
    }
    (args.out / "validation.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, default=json_default) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(payload, ensure_ascii=False, indent=2, default=json_default))


if __name__ == "__main__":
    main()
