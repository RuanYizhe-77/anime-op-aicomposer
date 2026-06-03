"""Pure-code Japanese vocal evaluation axes."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import mean
from typing import Any

from compose.lyrics import LyricLine, count_mora, count_similarity, lyric_prosody_score, lyric_rhyme_score


WEAK_MORA = {"を", "に", "へ", "の", "と", "が", "は", "も", "で", "ー", "ん", "っ"}


@dataclass(frozen=True)
class VocalEvalResult:
    lyric_rhyme: float
    lyric_prosody: float
    word_melody_fit: float
    vocal: float
    word_melody_details: dict[str, Any]


def lyric_lines_from_payload(lyrics_payload: dict[str, Any]) -> tuple[LyricLine, ...]:
    lines: list[LyricLine] = []
    for section in lyrics_payload["sections"]:
        for line in section["lines"]:
            lines.append(
                LyricLine(
                    segment_label=section["section_id"],
                    text_japanese=line["text_japanese"],
                    reading_kana=line["reading_kana"],
                    translation_english=line.get("translation_english", ""),
                )
            )
    return tuple(lines)


def grouped_alignment(alignment_payload: dict[str, Any]) -> dict[tuple[str, int, str, str], list[dict[str, Any]]]:
    groups: dict[tuple[str, int, str, str], list[dict[str, Any]]] = {}
    for item in alignment_payload["aligned"]:
        key = (item["section_id"], int(item["line_index"]), item["line_text"], item["line_reading"])
        groups.setdefault(key, []).append(item)
    return groups


def word_melody_fit_score(lyrics_payload: dict[str, Any], alignment_payload: dict[str, Any]) -> tuple[float, dict[str, Any]]:
    groups = grouped_alignment(alignment_payload)
    phrase_scores: list[float] = []
    line_start_scores: list[float] = []
    strong_content_scores: list[float] = []
    details: list[dict[str, Any]] = []

    for section in lyrics_payload["sections"]:
        for line_index, line in enumerate(section["lines"]):
            key = (section["section_id"], line_index, line["text_japanese"], line["reading_kana"])
            items = groups.get(key, [])
            mora_count = count_mora(line["reading_kana"])
            note_count = len(items)
            count_fit = count_similarity(mora_count, note_count)
            phrase_scores.append(count_fit)

            line_start = 1.0 if items and bool(items[0].get("strong_beat")) else 0.0
            line_start_scores.append(line_start)

            strong_items = [item for item in items if item.get("strong_beat")]
            if strong_items:
                strong_content = mean(0.25 if item["mora"] in WEAK_MORA else 1.0 for item in strong_items)
            else:
                strong_content = 0.0
            strong_content_scores.append(strong_content)
            details.append(
                {
                    "section_id": section["section_id"],
                    "line_index": line_index,
                    "text_japanese": line["text_japanese"],
                    "reading_kana": line["reading_kana"],
                    "mora_count": mora_count,
                    "note_count": note_count,
                    "count_fit": round(count_fit, 3),
                    "line_start_strong": bool(items and items[0].get("strong_beat")),
                    "strong_beat_mora": [item["mora"] for item in strong_items],
                    "strong_content_score": round(strong_content, 3),
                }
            )

    count_score = mean(phrase_scores) if phrase_scores else 0.0
    accent_score = 0.45 * (mean(line_start_scores) if line_start_scores else 0.0) + 0.55 * (
        mean(strong_content_scores) if strong_content_scores else 0.0
    )
    word_fit = 0.75 * count_score + 0.25 * accent_score
    return round(max(0.0, min(1.0, word_fit)), 3), {
        "count_score": round(count_score, 3),
        "accent_score": round(accent_score, 3),
        "line_details": details,
    }


def score_vocal_axes(lyrics_payload: dict[str, Any], alignment_payload: dict[str, Any]) -> VocalEvalResult:
    lines = lyric_lines_from_payload(lyrics_payload)
    rhyme = lyric_rhyme_score(lines)
    prosody = lyric_prosody_score(lines)
    word_fit, details = word_melody_fit_score(lyrics_payload, alignment_payload)
    vocal = round(0.30 * rhyme + 0.30 * prosody + 0.40 * word_fit, 3)
    return VocalEvalResult(
        lyric_rhyme=rhyme,
        lyric_prosody=prosody,
        word_melody_fit=word_fit,
        vocal=vocal,
        word_melody_details=details,
    )


def make_deliberate_mismatch(alignment_payload: dict[str, Any], *, keep_every: int = 4) -> dict[str, Any]:
    """Drop most note events while keeping the same lyric keys, creating a count mismatch."""

    mismatch = json.loads(json.dumps(alignment_payload, ensure_ascii=False))
    kept: list[dict[str, Any]] = []
    per_line_seen: dict[tuple[str, int, str], int] = {}
    for item in mismatch["aligned"]:
        key = (item["section_id"], int(item["line_index"]), item["line_text"])
        seen = per_line_seen.get(key, 0)
        if seen % keep_every == 0:
            kept.append(item)
        per_line_seen[key] = seen + 1
    mismatch["aligned"] = kept
    mismatch["total_notes"] = len(kept)
    mismatch["mismatch_note"] = f"deliberate sanity mismatch: kept every {keep_every}th note event"
    return mismatch


def write_eval(path: Path, result: VocalEvalResult) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(asdict(result), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
