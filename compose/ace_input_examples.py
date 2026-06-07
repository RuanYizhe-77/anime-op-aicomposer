"""Local ACE-Step few-shot examples for direct input selection."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[1]
FEWSHOT_PATH = REPO_ROOT / "data" / "acestep_fewshots.json"


FALLBACK_EXAMPLES: tuple[dict[str, Any], ...] = (
    {
        "source_file": "fallback_battle",
        "caption": (
            "An energetic J-rock anime opening with driving drums, electric guitars, "
            "urgent lead vocals, tense verses, and an explosive chorus. Language: Japanese."
        ),
        "lyrics": "[Intro]\n夜明けを裂いて\n[Verse 1]\n胸の奥で火が灯る\n[Chorus]\n走り出せ 未来へ\n",
        "bpm": 160,
        "keyscale": "E minor",
        "timesignature": "4/4",
        "vocal_language": "Japanese",
        "duration_sec": 75,
        "notes": "Inline fallback only; use local data/acestep_fewshots.json when present.",
    },
    {
        "source_file": "fallback_healing",
        "caption": (
            "A gentle healing anime ending with warm piano, soft strings, intimate vocals, "
            "quiet verses, and a luminous chorus. Language: Japanese."
        ),
        "lyrics": "[Intro]\n光が揺れる\n[Verse 1]\n小さな声に耳を澄ます\n[Chorus]\nやさしい明日へ帰ろう\n",
        "bpm": 78,
        "keyscale": "F major",
        "timesignature": "4/4",
        "vocal_language": "Japanese",
        "duration_sec": 75,
        "notes": "Inline fallback only; use local data/acestep_fewshots.json when present.",
    },
)


DEFAULT_SPREAD = ("example_131", "example_132", "example_137", "example_133", "example_150", "example_153")
GENRE_BIASES = {
    "battle": ("example_131", "example_141", "example_135", "example_132", "example_153", "example_150"),
    "action": ("example_131", "example_141", "example_135", "example_137", "example_153", "example_134"),
    "healing": ("example_150", "example_133", "example_139", "example_134", "example_132", "example_131"),
    "iyashi": ("example_150", "example_133", "example_139", "example_143", "example_134", "example_131"),
    "mystery": ("example_135", "example_143", "example_153", "example_133", "example_131", "example_150"),
    "noir": ("example_135", "example_143", "example_153", "example_134", "example_141", "example_150"),
    "idol": ("example_132", "example_144", "example_137", "example_150", "example_131", "example_153"),
    "romance": ("example_139", "example_133", "example_150", "example_134", "example_132", "example_135"),
}


def load_acestep_fewshots() -> list[dict[str, Any]]:
    """Load local ACE-Step examples, falling back only if the file is absent/broken."""

    if not FEWSHOT_PATH.exists():
        return [dict(item) for item in FALLBACK_EXAMPLES]
    try:
        payload = json.loads(FEWSHOT_PATH.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return [dict(item) for item in FALLBACK_EXAMPLES]
    examples = payload.get("examples", []) if isinstance(payload, dict) else payload
    if not isinstance(examples, list) or not examples:
        return [dict(item) for item in FALLBACK_EXAMPLES]
    return [item for item in examples if isinstance(item, dict)]


def _brief_genre_text(brief: dict[str, Any] | None) -> str:
    if not brief:
        return ""
    parts = [
        str(brief.get("genre", "")),
        str(brief.get("genre_tone", "")),
        str(brief.get("title_jp", "")),
        str(brief.get("logline_jp", "")),
        " ".join(str(item) for item in brief.get("themes_jp", []) if item),
    ]
    return " ".join(parts).lower()


def _select_source_files(brief: dict[str, Any] | None, k: int) -> tuple[str, ...]:
    text = _brief_genre_text(brief)
    for key, source_files in GENRE_BIASES.items():
        if key in text:
            return source_files[:k]
    if any(token in text for token in ("戦", "バトル", "アクション", "battle")):
        return GENRE_BIASES["battle"][:k]
    if any(token in text for token in ("癒", "猫", "healing", "iyashi")):
        return GENRE_BIASES["healing"][:k]
    if any(token in text for token in ("霧", "謎", "探偵", "mystery", "detective")):
        return GENRE_BIASES["mystery"][:k]
    return DEFAULT_SPREAD[:k]


def _compact_lyrics(lyrics: str, limit: int = 420) -> str:
    text = lyrics.strip()
    if len(text) <= limit:
        return text
    return text[: limit - 3].rstrip() + "..."


def get_acestep_fewshot_text(brief: dict[str, Any] | None = None, k: int = 6) -> str:
    """Render a compact genre-spread few-shot prompt block."""

    examples = load_acestep_fewshots()
    by_source = {str(item.get("source_file", "")): item for item in examples}
    selected: list[dict[str, Any]] = []
    for source_file in _select_source_files(brief, max(1, k)):
        item = by_source.get(source_file)
        if item:
            selected.append(item)
    for item in examples:
        if len(selected) >= k:
            break
        if item not in selected:
            selected.append(item)

    lines = [
        "Use these local ACE-Step examples as style and format references only. Do not copy content.",
        "Caption: English natural-language style/mood/instrument/vocal/arrangement description with dynamic arc in prose; no lyrics in caption; include Language: Japanese.",
        "Lyrics: original Japanese lyrics with concise ACE section tags such as [Intro], [Verse 1], [Pre-Chorus], [Chorus], [Bridge], [Final Chorus], [Outro]; sparse descriptors are allowed.",
        "Metadata: bpm, keyscale, timesignature, vocal_language, duration_sec. No real anime, songs, artists, studios, labels, companies, or franchises.",
    ]
    for idx, item in enumerate(selected[:k], start=1):
        lines.extend(
            [
                f"EXAMPLE {idx} ({item.get('source_file', 'local')}):",
                f"caption: {item.get('caption', '')}",
                f"lyrics: {_compact_lyrics(str(item.get('lyrics', '')))}",
                (
                    "metadata: "
                    f"bpm={item.get('bpm')}, keyscale={item.get('keyscale')}, "
                    f"timesignature={item.get('timesignature', '4/4')}, "
                    f"vocal_language={item.get('vocal_language', 'Japanese')}, "
                    f"duration_sec={item.get('duration_sec')}"
                ),
            ]
        )
    return "\n".join(lines)
