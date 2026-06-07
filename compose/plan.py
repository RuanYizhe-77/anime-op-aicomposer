"""Story-to-music-plan stage for AI Composer."""

from __future__ import annotations

import argparse
import json
import os
import re
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

try:
    from openai import OpenAI
except ModuleNotFoundError:  # pragma: no cover - env-dependent fallback.
    from compose.llm_client import OpenAI

from compose.lyrics import LyricLine, count_mora, katakana_to_hiragana, romaji_to_hiragana


DEFAULT_ENDPOINT = "http://127.0.0.1:8000/v1"
DEFAULT_MODEL = "Qwen2.5-32B-Instruct"


@dataclass(frozen=True)
class AnimeBrief:
    title_working: str
    genre: str
    tone: str
    synopsis: str
    main_characters: list[dict[str, str]]
    emotional_arc_intended: str
    notes: str = ""
    schema: str = "legacy"
    slug: str = ""
    title_jp: str = ""
    title_reading: str = ""
    title_romaji_slug: str = ""
    logline_jp: str = ""
    sekkai_jp: str = ""
    arasuji_jp: str = ""
    characters_jp: list[dict[str, str]] = field(default_factory=list)
    themes_jp: list[str] = field(default_factory=list)
    key_scenes_jp: list[str] = field(default_factory=list)
    production_note_jp: str = ""
    planner_note: str = ""


@dataclass(frozen=True)
class PlanSegment:
    label: str
    narrative_function: str
    bars: int
    valence: float
    arousal: float
    active_instruments: tuple[str, ...] = ()
    rhythmic_density: str = "steady"
    harmonic_color: str = "neutral"
    motif_role: str = "develop"
    arrangement_reason: str = ""
    stage_direction: str = ""
    arousal_ordinal: str = ""


@dataclass(frozen=True)
class MainMotif:
    scale_degrees: tuple[int, ...]
    rhythm_beats: tuple[float, ...]
    contour: str
    reason: str


@dataclass(frozen=True)
class MusicPlan:
    title: str
    source_brief_title: str
    genre_tone: str
    target_emotion: str
    valence: float
    arousal: float
    mode: str
    tempo_range: dict[str, int]
    arc: list[PlanSegment]
    main_motif: MainMotif
    lyrics: list[LyricLine]
    instrumentation_hints: list[str]
    chord_tendency: str
    rationale: str
    stage_directions: list[dict[str, str]] = field(default_factory=list)
    derived_from_stage_plan: bool = False
    ordinal_proxy: bool = False
    tempo_bucket: str = ""


def clamp(value: float, lo: float = -1.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, value))


def affect_float(value: Any, kind: str) -> float:
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value).strip().lower().replace("_", " ")
    try:
        return float(text)
    except ValueError:
        pass
    if kind == "valence":
        if any(token in text for token in ("positive", "warm", "hope", "bright", "gentle")):
            return 0.45
        if any(token in text for token in ("negative", "dark", "oppressed", "tense", "sad")):
            return -0.45
        return 0.0
    if any(token in text for token in ("very high", "explosive", "eruption", "full")):
        return 0.95
    if any(token in text for token in ("high", "intense")):
        return 0.80
    if any(token in text for token in ("medium", "moderate")):
        return 0.55
    if "very low" in text or "minimal" in text:
        return 0.10
    if "low" in text or "calm" in text:
        return 0.25
    return 0.50


def extract_json(text: str) -> dict[str, Any]:
    fenced = re.findall(r"```json\s*(.*?)```", text, flags=re.DOTALL)
    candidates = fenced if fenced else re.findall(r"\{.*\}", text, flags=re.DOTALL)
    for candidate in candidates:
        try:
            return json.loads(candidate.strip())
        except json.JSONDecodeError:
            continue
    raise ValueError(f"could not parse JSON from model output:\n{text}")


KANA_ROMAJI_DIGRAPHS = {
    "きゃ": "kya",
    "きゅ": "kyu",
    "きょ": "kyo",
    "しゃ": "sha",
    "しゅ": "shu",
    "しょ": "sho",
    "ちゃ": "cha",
    "ちゅ": "chu",
    "ちょ": "cho",
    "にゃ": "nya",
    "にゅ": "nyu",
    "にょ": "nyo",
    "ひゃ": "hya",
    "ひゅ": "hyu",
    "ひょ": "hyo",
    "みゃ": "mya",
    "みゅ": "myu",
    "みょ": "myo",
    "りゃ": "rya",
    "りゅ": "ryu",
    "りょ": "ryo",
    "ぎゃ": "gya",
    "ぎゅ": "gyu",
    "ぎょ": "gyo",
    "じゃ": "ja",
    "じゅ": "ju",
    "じょ": "jo",
    "びゃ": "bya",
    "びゅ": "byu",
    "びょ": "byo",
    "ぴゃ": "pya",
    "ぴゅ": "pyu",
    "ぴょ": "pyo",
}

KANA_ROMAJI = {
    "あ": "a",
    "い": "i",
    "う": "u",
    "え": "e",
    "お": "o",
    "か": "ka",
    "き": "ki",
    "く": "ku",
    "け": "ke",
    "こ": "ko",
    "が": "ga",
    "ぎ": "gi",
    "ぐ": "gu",
    "げ": "ge",
    "ご": "go",
    "さ": "sa",
    "し": "shi",
    "す": "su",
    "せ": "se",
    "そ": "so",
    "ざ": "za",
    "じ": "ji",
    "ず": "zu",
    "ぜ": "ze",
    "ぞ": "zo",
    "た": "ta",
    "ち": "chi",
    "つ": "tsu",
    "て": "te",
    "と": "to",
    "だ": "da",
    "ぢ": "ji",
    "づ": "zu",
    "で": "de",
    "ど": "do",
    "な": "na",
    "に": "ni",
    "ぬ": "nu",
    "ね": "ne",
    "の": "no",
    "は": "ha",
    "ひ": "hi",
    "ふ": "fu",
    "へ": "he",
    "ほ": "ho",
    "ば": "ba",
    "び": "bi",
    "ぶ": "bu",
    "べ": "be",
    "ぼ": "bo",
    "ぱ": "pa",
    "ぴ": "pi",
    "ぷ": "pu",
    "ぺ": "pe",
    "ぽ": "po",
    "ま": "ma",
    "み": "mi",
    "む": "mu",
    "め": "me",
    "も": "mo",
    "や": "ya",
    "ゆ": "yu",
    "よ": "yo",
    "ら": "ra",
    "り": "ri",
    "る": "ru",
    "れ": "re",
    "ろ": "ro",
    "わ": "wa",
    "を": "wo",
    "ん": "n",
}


def kana_to_romaji(text: str) -> str:
    hira = katakana_to_hiragana(text)
    out: list[str] = []
    idx = 0
    while idx < len(hira):
        char = hira[idx]
        if char.isspace() or char in "・/／-":
            out.append(" ")
            idx += 1
            continue
        if char == "っ" and idx + 1 < len(hira):
            next_pair = hira[idx + 1 : idx + 3]
            next_single = hira[idx + 1]
            next_romaji = KANA_ROMAJI_DIGRAPHS.get(next_pair) or KANA_ROMAJI.get(next_single, "")
            if next_romaji:
                out.append(next_romaji[0])
            idx += 1
            continue
        pair = hira[idx : idx + 2]
        if pair in KANA_ROMAJI_DIGRAPHS:
            out.append(KANA_ROMAJI_DIGRAPHS[pair])
            idx += 2
            continue
        if char == "ー":
            if out:
                last = out[-1]
                for vowel in reversed(last):
                    if vowel in "aeiou":
                        out.append(vowel)
                        break
            idx += 1
            continue
        romaji = KANA_ROMAJI.get(char)
        if romaji:
            out.append(romaji)
        elif "a" <= char.lower() <= "z" or char.isdigit():
            out.append(char.lower())
        else:
            out.append(" ")
        idx += 1
    text_out = "".join(out)
    text_out = re.sub(r"\s+", " ", text_out).strip()
    return text_out


def slugify_romaji(text: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")
    return slug or "untitled"


def display_title_from_romaji(text: str) -> str:
    return " ".join(part.capitalize() for part in re.split(r"[\s_]+", text) if part) or "Untitled"


def load_brief(path: Path) -> AnimeBrief:
    raw = json.loads(path.read_text())
    if raw.get("schema") == "kikaku_v1":
        required = {
            "slug",
            "genre",
            "title_jp",
            "title_reading",
            "logline_jp",
            "sekkai_jp",
            "arasuji_jp",
            "characters_jp",
            "themes_jp",
        }
        missing = sorted(required - raw.keys())
        if missing:
            raise ValueError(f"kikaku_v1 brief is missing required fields: {missing}")
        title_romaji = kana_to_romaji(str(raw["title_reading"]))
        title_romaji_slug = slugify_romaji(title_romaji)
        characters_jp = list(raw.get("characters_jp", []))
        main_characters = [
            {"name": str(item.get("name_jp", "")), "description": str(item.get("desc_jp", ""))}
            for item in characters_jp
            if isinstance(item, dict)
        ]
        return AnimeBrief(
            title_working=display_title_from_romaji(title_romaji),
            genre=str(raw["genre"]),
            tone="to be inferred by the music planner from the Japanese kikaku",
            synopsis=str(raw["arasuji_jp"]),
            main_characters=main_characters,
            emotional_arc_intended="",
            notes=str(raw.get("production_note_jp", "")),
            schema="kikaku_v1",
            slug=str(raw.get("slug") or title_romaji_slug),
            title_jp=str(raw["title_jp"]),
            title_reading=str(raw["title_reading"]),
            title_romaji_slug=title_romaji_slug,
            logline_jp=str(raw["logline_jp"]),
            sekkai_jp=str(raw["sekkai_jp"]),
            arasuji_jp=str(raw["arasuji_jp"]),
            characters_jp=characters_jp,
            themes_jp=[str(item) for item in raw.get("themes_jp", [])],
            key_scenes_jp=[str(item) for item in raw.get("key_scenes_jp", [])],
            production_note_jp=str(raw.get("production_note_jp", "")),
            planner_note=str(raw.get("planner_input", {}).get("note", "")) if isinstance(raw.get("planner_input"), dict) else "",
        )
    required = {
        "title_working",
        "genre",
        "tone",
        "synopsis",
        "main_characters",
        "emotional_arc_intended",
    }
    missing = sorted(required - raw.keys())
    if missing:
        raise ValueError(f"brief is missing required fields: {missing}")
    return AnimeBrief(
        title_working=str(raw["title_working"]),
        genre=str(raw["genre"]),
        tone=str(raw["tone"]),
        synopsis=str(raw["synopsis"]),
        main_characters=list(raw["main_characters"]),
        emotional_arc_intended=str(raw["emotional_arc_intended"]),
        notes=str(raw.get("notes", "")),
    )


def validate_lyrics(raw: dict[str, Any], arc: list[PlanSegment], require_lyrics: bool) -> list[LyricLine]:
    raw_lines = raw.get("lyrics", [])
    if not raw_lines:
        if require_lyrics:
            raise ValueError("plan.lyrics must contain Japanese lyric lines")
        return []
    if not isinstance(raw_lines, list):
        raise ValueError("plan.lyrics must be a list")
    if require_lyrics and not 2 <= len(raw_lines) <= 8:
        raise ValueError("plan.lyrics must contain 2-8 compact lines")

    labels = {segment.label for segment in arc}
    lyrics: list[LyricLine] = []
    for idx, item in enumerate(raw_lines):
        if not isinstance(item, dict):
            raise ValueError("each lyric line must be an object")
        default_label = arc[min(idx, len(arc) - 1)].label
        segment_label = normalize_segment_label(item.get("segment_label", default_label), idx)
        if segment_label not in labels:
            segment_label = default_label
        text = str(item.get("text_japanese", item.get("text", item.get("line", "")))).strip()
        reading = str(
            item.get(
                "reading_kana",
                item.get("reading_hiragana", item.get("reading_katakana", item.get("kana", item.get("reading", "")))),
            )
        ).strip()
        if count_mora(reading) == 0 and any("a" <= char.lower() <= "z" for char in reading):
            reading = romaji_to_hiragana(reading)
        translation = str(item.get("translation_english", item.get("translation", ""))).strip()
        if require_lyrics and (not text or count_mora(reading) == 0):
            raise ValueError("each required lyric line needs text_japanese and reading_kana")
        lyrics.append(
            LyricLine(
                segment_label=segment_label,
                text_japanese=text,
                reading_kana=reading,
                translation_english=translation,
            )
        )
    if require_lyrics:
        covered = {line.segment_label for line in lyrics}
        for segment in arc:
            if segment.label not in covered:
                raise ValueError(f"lyrics missing required segment {segment.label!r}; fixed lyric templates are disabled")
    return lyrics


def normalize_instruments(items: Any) -> tuple[str, ...]:
    if not isinstance(items, list):
        return ()
    allowed = {
        "lead",
        "harmony",
        "bass",
        "drums",
        "light drums",
        "percussion",
        "piano",
        "strings",
        "synth",
        "guitar",
        "distorted guitar",
        "brass",
        "acoustic",
    }
    normalized: list[str] = []
    for item in items:
        value = str(item).strip().lower().replace("_", " ")
        if value == "vocals":
            value = "lead"
        if value in allowed and value not in normalized:
            normalized.append(value)
    return tuple(normalized[:6])


def default_active_instruments(arousal: float) -> tuple[str, ...]:
    if arousal < 0.35:
        return ("lead", "harmony")
    if arousal < 0.72:
        return ("lead", "harmony", "bass", "light drums")
    return ("lead", "harmony", "bass", "drums", "guitar", "brass")


def normalize_density(value: Any, arousal: float) -> str:
    text = str(value).strip().lower().replace("_", " ")
    if any(token in text for token in ("sparse", "thin", "minimal")):
        return "sparse"
    if any(token in text for token in ("eruption", "explosive", "full")):
        return "eruption"
    if any(token in text for token in ("dense", "driving", "fast")):
        return "eruption" if arousal >= 0.82 else "driving"
    return "steady"


def normalize_harmonic_color(value: Any, valence: float) -> str:
    text = str(value).strip().lower().replace("_", " ")
    if any(token in text for token in ("dark", "shadow", "minor")):
        return "dark"
    if any(token in text for token in ("tense", "unstable", "dissonant")):
        return "unstable"
    if any(token in text for token in ("bright", "major")):
        return "bright"
    if any(token in text for token in ("resolved", "resolution")):
        return "resolved"
    return "warm" if valence >= 0 else "unstable"


def normalize_motif_role(value: Any, arousal: float) -> str:
    text = str(value).strip().lower().replace("_", " ")
    if any(token in text for token in ("intro", "introduce", "setup", "incipient", "seed")):
        return "introduce"
    if any(token in text for token in ("hook", "chorus", "repeat", "repetition", "full", "climax")):
        return "hook"
    if any(token in text for token in ("resolve", "ending")):
        return "resolve"
    if any(token in text for token in ("thin", "fragment")):
        return "thin"
    return "hook" if arousal >= 0.85 else "develop"


def validate_main_motif(raw: dict[str, Any]) -> MainMotif:
    motif = raw.get("main_motif", {})
    if not isinstance(motif, dict):
        motif = {}
    degrees_raw = motif.get("scale_degrees", (0, 2, 4, 3, 2, 5))
    if not isinstance(degrees_raw, list) or not degrees_raw:
        degrees_raw = [0, 2, 4, 3, 2, 5]
    degrees = tuple(max(0, min(6, int(value))) for value in degrees_raw[:8])
    if len(degrees) < 4:
        degrees = (0, 2, 4, 3, 2, 5)

    rhythm_raw = motif.get("rhythm_beats", (0.5,) * len(degrees))
    if not isinstance(rhythm_raw, list) or not rhythm_raw:
        rhythm_raw = [0.5] * len(degrees)
    rhythm = tuple(max(0.25, min(2.0, float(value))) for value in rhythm_raw[: len(degrees)])
    if len(rhythm) < len(degrees):
        rhythm = rhythm + (0.5,) * (len(degrees) - len(rhythm))
    return MainMotif(
        scale_degrees=degrees,
        rhythm_beats=rhythm,
        contour=str(motif.get("contour", "memorable rising contour")),
        reason=str(motif.get("reason", "recurring OP hook motif")),
    )


def normalize_segment_label(value: Any, index: int) -> str:
    text = str(value or "").strip().lower()
    if "intro" in text or "導入" in text:
        return "intro"
    if "pre" in text or "bridge" in text or "助走" in text:
        return "pre_chorus"
    if "chorus" in text or "hook" in text or "climax" in text or "サビ" in text or "高潮" in text:
        return "chorus"
    if "outro" in text or "ending" in text or "終" in text:
        return "outro"
    if "verse" in text or "aメロ" in text or "bメロ" in text:
        return f"verse_{index}"
    slug = re.sub(r"[^a-z0-9]+", "_", text).strip("_")
    return slug or f"section_{index + 1}"


def _text_has(text: str, tokens: tuple[str, ...]) -> bool:
    lowered = text.lower()
    return any(token.lower() in lowered for token in tokens)


LOW_ENERGY_WORDS = (
    "quiet",
    "sparse",
    "minimal",
    "restrained",
    "soft",
    "gentle",
    "calm",
    "still",
    "hushed",
    "solo",
    "morning",
    "seaside",
    "breath",
    "余白",
    "静",
    "穏",
    "柔ら",
    "ささやか",
    "ひっそり",
    "朝",
    "海辺",
    "湯気",
)

MID_ENERGY_WORDS = (
    "rising",
    "build",
    "gather",
    "steady",
    "moving",
    "pulse",
    "lift",
    "hope",
    "driving",
    "集",
    "歩",
    "高ま",
    "進",
    "灯",
)

HIGH_ENERGY_WORDS = (
    "explosive",
    "eruption",
    "full",
    "fullest",
    "climax",
    "peak",
    "anthem",
    "battle",
    "launch",
    "defiant",
    "chase",
    "sprint",
    "roar",
    "crash",
    "决",
    "決",
    "爆",
    "全開",
    "疾走",
    "戦",
    "叫",
    "熱",
    "激",
    "クライマックス",
    "サビ",
)

POSITIVE_WORDS = (
    "warm",
    "luminous",
    "hope",
    "hopeful",
    "bright",
    "healing",
    "tender",
    "gentle",
    "playful",
    "home",
    "sun",
    "cafe",
    "再生",
    "休息",
    "陽",
    "光",
    "柔ら",
    "居場所",
    "縁",
    "猫",
    "カフェ",
)

NEGATIVE_WORDS = (
    "dark",
    "tense",
    "horror",
    "mystery",
    "noir",
    "grief",
    "loss",
    "oppressed",
    "shadow",
    "uncanny",
    "fog",
    "night",
    "悲",
    "喪失",
    "闇",
    "謎",
    "霧",
    "夜",
    "怪",
    "不穏",
    "孤独",
)

INSTRUMENT_KEYWORDS = {
    "piano": ("piano", "ピアノ"),
    "strings": ("strings", "string", "violin", "ストリングス", "弦"),
    "synth": ("synth", "electronic", "電子", "シンセ"),
    "brass": ("brass", "horn", "金管", "ブラス"),
    "distorted guitar": ("distorted guitar", "heavy guitar", "guitar", "ギター"),
    "acoustic": ("acoustic", "アコースティック"),
    "bass": ("bass", "ベース"),
    "drums": ("drums", "drum", "percussion", "ドラム", "打楽器"),
    "light drums": ("light drums", "brush", "軽いドラム"),
}


def section_stage_text(item: dict[str, Any]) -> str:
    parts: list[str] = []
    for key in (
        "label",
        "section",
        "role",
        "narrative_role",
        "stage_direction",
        "direction",
        "emotion",
        "arrangement",
        "instrumentation",
        "density",
        "color",
        "why",
    ):
        value = item.get(key)
        if isinstance(value, list):
            parts.extend(str(entry) for entry in value)
        elif value is not None:
            parts.append(str(value))
    return " ".join(parts)


AROUSAL_ORDINAL_VALUES = {
    "low": 0.20,
    "mid": 0.50,
    "peak": 0.80,
}

TEMPO_BUCKETS = {
    "slow": {"min": 70, "max": 90},
    "mid": {"min": 100, "max": 130},
    "fast": {"min": 145, "max": 170},
}


def derive_segment_arousal_ordinal(text: str, index: int, total: int, is_climax: bool) -> str:
    if is_climax or _text_has(text, HIGH_ENERGY_WORDS):
        return "peak"
    if _text_has(text, LOW_ENERGY_WORDS):
        return "low"
    if total >= 3 and index == total - 1 and _text_has(text, ("settle", "return", "resolve", "余韻", "帰", "戻")):
        return "low"
    if index == 0 and not _text_has(text, HIGH_ENERGY_WORDS):
        return "low"
    return "mid"


def derive_segment_arousal(text: str, index: int, total: int, is_climax: bool) -> float:
    ordinal = derive_segment_arousal_ordinal(text, index, total, is_climax)
    return AROUSAL_ORDINAL_VALUES[ordinal]


def derive_segment_valence(text: str, brief: AnimeBrief) -> float:
    score = 0.0
    combined = " ".join((text, brief.genre, " ".join(brief.themes_jp)))
    if _text_has(combined, POSITIVE_WORDS):
        score += 0.45
    if _text_has(combined, NEGATIVE_WORDS):
        score -= 0.42
    if _text_has(combined, ("bittersweet", "mixed", "ambiguous", "揺", "迷", "未解決")):
        score *= 0.55
    return round(max(-0.85, min(0.85, score)), 3)


def derive_density(text: str, arousal: float) -> str:
    if _text_has(text, ("sparse", "minimal", "solo", "thin", "余白", "ひっそり")) or arousal < 0.34:
        return "sparse"
    if _text_has(text, ("explosive", "eruption", "full", "fullest", "全開", "爆")) or arousal >= 0.80:
        return "eruption"
    if _text_has(text, ("driving", "pulse", "疾走", "高ま")) or arousal >= 0.58:
        return "driving"
    return "steady"


def derive_harmonic_color(text: str, valence: float) -> str:
    if _text_has(text, ("dark", "minor", "shadow", "tense", "不穏", "闇", "夜", "霧")):
        return "dark" if valence < -0.25 else "unstable"
    if _text_has(text, ("unstable", "dissonant", "uneasy", "揺", "迷")):
        return "unstable"
    if _text_has(text, ("resolved", "home", "return", "帰", "居場所")):
        return "resolved"
    if _text_has(text, ("bright", "luminous", "光", "陽")):
        return "bright"
    return "warm" if valence >= 0.15 else "unstable" if valence < -0.15 else "neutral"


def derive_instruments(text: str, arousal: float, valence: float, brief: AnimeBrief) -> tuple[str, ...]:
    found: list[str] = []
    combined = " ".join((text, brief.genre))
    for instrument, tokens in INSTRUMENT_KEYWORDS.items():
        if _text_has(combined, tokens) and instrument not in found:
            found.append(instrument)
    if not found:
        if "癒し" in brief.genre or "日常" in brief.genre:
            found = ["acoustic", "piano", "strings", "light drums"]
        elif "ミステリー" in brief.genre or "ホラー" in brief.genre:
            found = ["piano", "strings", "synth", "bass", "light drums"]
        elif "スポーツ" in brief.genre:
            found = ["drums", "bass", "guitar", "brass"]
        elif "SF" in brief.genre:
            found = ["synth", "bass", "drums", "strings"]
        else:
            found = ["synth", "strings", "bass", "drums", "distorted guitar", "brass"]
    if arousal < 0.34:
        keep = [item for item in found if item in {"piano", "strings", "acoustic", "synth", "light drums"}]
        found = keep[:3] or found[:2]
    elif arousal >= 0.78:
        for item in ("drums", "bass"):
            if item not in found:
                found.append(item)
        if valence < 0 and "distorted guitar" not in found:
            found.append("distorted guitar")
    return tuple(found[:6])


def derive_motif_role(label: str, text: str, arousal: float, is_climax: bool) -> str:
    lowered = " ".join((label, text)).lower()
    if "intro" in lowered or "導入" in lowered:
        return "introduce"
    if is_climax or "chorus" in lowered or "hook" in lowered or "サビ" in lowered:
        return "hook"
    if _text_has(lowered, ("resolve", "ending", "outro", "余韻", "帰")):
        return "resolve"
    if arousal < 0.30:
        return "thin"
    return "develop"


def stage_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    return text in {"1", "true", "yes", "y", "main", "climax", "peak"}


def derive_mode_tempo(brief: AnimeBrief, sections_text: str, arc: list[PlanSegment]) -> tuple[str, str, dict[str, int]]:
    combined = " ".join((brief.genre, brief.logline_jp, brief.arasuji_jp, sections_text))
    major_hit = _text_has(combined, ("癒し", "日常", "カフェ", "猫", "healing", "comedy", "warm", "gentle", "cafe", "陽", "光", "恋愛"))
    minor_hit = _text_has(combined, ("battle", "tense", "mystery", "noir", "horror", "少年バトル", "ミステリー", "ホラー", "戦", "闇", "夜", "霧", "怪", "不穏"))
    if major_hit and minor_hit:
        mode = "ambiguous"
    elif minor_hit:
        mode = "minor"
    elif major_hit:
        mode = "major"
    else:
        mean_valence = sum((segment.valence for segment in arc), 0.0) / max(1, len(arc))
        mode = "major" if mean_valence > 0.20 else "minor" if mean_valence < -0.20 else "ambiguous"

    if _text_has(combined, ("calm", "quiet", "sparse", "gentle", "healing", "癒し", "静", "穏", "余白")):
        bucket = "slow"
    elif _text_has(combined, ("battle", "explosive", "driving", "fast", "chase", "sprint", "sports", "疾走", "全開", "戦", "スポーツ")):
        bucket = "fast"
    else:
        peak_count = sum(1 for segment in arc if segment.arousal_ordinal == "peak")
        bucket = "fast" if peak_count >= 2 else "mid"
    return mode, bucket, dict(TEMPO_BUCKETS[bucket])


def derive_main_motif(mode: str, max_arousal: float, mean_valence: float) -> MainMotif:
    if max_arousal >= 0.78 and mode == "minor":
        return MainMotif((0, 2, 3, 5, 3, 2), (0.5, 0.5, 1.0, 0.5, 0.5, 1.0), "rising urgent hook", "derived from high-energy stage climax")
    if mean_valence >= 0.25:
        return MainMotif((0, 2, 4, 5, 4, 2), (1.0, 0.5, 0.5, 1.0, 1.0, 1.0), "gentle rise and return", "derived from warm stage direction")
    if mode == "ambiguous":
        return MainMotif((0, 1, 4, 3, 1, 5), (0.5, 0.5, 1.0, 0.5, 0.5, 1.0), "floating unresolved contour", "derived from ambiguous stage direction")
    return MainMotif((0, 1, 3, 2, 1, 4), (0.5, 0.5, 1.0, 0.5, 0.5, 1.0), "tight uneasy rise", "derived from tense stage direction")


def validate_stage_plan(raw: dict[str, Any], brief: AnimeBrief, require_lyrics: bool = False) -> MusicPlan:
    raw_sections = raw.get("sections", raw.get("stage_directions"))
    if not isinstance(raw_sections, list) or not 2 <= len(raw_sections) <= 5:
        raise ValueError("stage plan must contain 2-5 natural-language sections")
    if any(key in raw for key in ("valence", "arousal", "mode", "tempo_range", "tempo_bpm")):
        raise ValueError("stage plan must not ask the LLM to provide valence/arousal/mode/tempo numbers")

    bar_patterns = {
        2: (8, 8),
        3: (4, 8, 8),
        4: (4, 8, 8, 4),
        5: (4, 6, 8, 6, 4),
    }
    section_texts = [section_stage_text(item if isinstance(item, dict) else {"stage_direction": item}) for item in raw_sections]
    climax_markers = [
        idx
        for idx, text in enumerate(section_texts)
        if _text_has(text, ("climax", "peak", "fullest", "chorus", "hook", "サビ", "高潮", "クライマックス", "全開"))
    ]
    climax_idx = climax_markers[-1] if climax_markers else max(0, len(section_texts) - 2)

    arc: list[PlanSegment] = []
    for idx, raw_item in enumerate(raw_sections):
        item = raw_item if isinstance(raw_item, dict) else {"stage_direction": str(raw_item)}
        text = section_texts[idx]
        label = normalize_segment_label(item.get("label", item.get("section", "")), idx)
        is_climax = stage_bool(item.get("is_climax", False)) or idx == climax_idx
        arousal_ordinal = derive_segment_arousal_ordinal(text, idx, len(raw_sections), is_climax)
        arousal = AROUSAL_ORDINAL_VALUES[arousal_ordinal]
        valence = derive_segment_valence(text, brief)
        density = derive_density(text, arousal)
        harmonic_color = derive_harmonic_color(text, valence)
        instruments = derive_instruments(text, arousal, valence, brief)
        role = str(item.get("role", item.get("narrative_role", item.get("narrative_function", "")))).strip()
        stage_direction = str(item.get("stage_direction", item.get("direction", text))).strip()
        arc.append(
            PlanSegment(
                label=label,
                narrative_function=role or stage_direction[:80] or label,
                bars=bar_patterns[len(raw_sections)][idx],
                valence=valence,
                arousal=arousal,
                active_instruments=instruments,
                rhythmic_density=density,
                harmonic_color=harmonic_color,
                motif_role=derive_motif_role(label, text, arousal, is_climax),
                arrangement_reason=f"Derived from stage direction: {stage_direction[:160]}",
                stage_direction=stage_direction,
                arousal_ordinal=arousal_ordinal,
            )
        )

    sections_joined = " ".join(section_texts)
    mode, tempo_bucket, tempo_range = derive_mode_tempo(brief, sections_joined, arc)
    mean_valence = sum((segment.valence for segment in arc), 0.0) / max(1, len(arc))
    mean_arousal = sum((segment.arousal for segment in arc), 0.0) / max(1, len(arc))
    max_arousal = max((segment.arousal for segment in arc), default=0.5)
    motif = derive_main_motif(mode, max_arousal, mean_valence)

    raw_for_lyrics = dict(raw)
    lyrics = validate_lyrics(raw_for_lyrics, arc, require_lyrics=require_lyrics)
    hints: list[str] = []
    for segment in arc:
        for instrument in segment.active_instruments:
            if instrument not in hints:
                hints.append(instrument)
    if not hints:
        hints = list(default_active_instruments(mean_arousal))

    stage_directions = [
        {
            "label": segment.label,
            "stage_direction": segment.stage_direction,
            "arousal_ordinal": segment.arousal_ordinal,
            "derived_arousal": f"{segment.arousal:.2f}",
            "ordinal_proxy": "true",
            "derived_valence": f"{segment.valence:.3f}",
            "derived_density": segment.rhythmic_density,
            "derived_harmonic_color": segment.harmonic_color,
        }
        for segment in arc
    ]
    rationale = str(raw.get("rationale", raw.get("why", ""))).strip()
    derivation = (
        "Deterministic derivation: mode/tempo/arc/instruments were mapped from natural-language stage "
        "directions; the LLM did not supply numeric targets."
    )
    if rationale:
        rationale = f"{rationale} {derivation}"
    else:
        rationale = derivation
    return MusicPlan(
        title=str(raw.get("title", brief.title_working)),
        source_brief_title=str(raw.get("source_brief_title", brief.title_working)),
        genre_tone=str(raw.get("genre_tone", brief.genre)),
        target_emotion=str(raw.get("op_concept", raw.get("target_emotion", "stage-directed OP plan"))),
        valence=round(mean_valence, 3),
        arousal=round(mean_arousal, 3),
        mode=mode,
        tempo_range=tempo_range,
        arc=arc,
        main_motif=motif,
        lyrics=lyrics,
        instrumentation_hints=hints[:8],
        chord_tendency={
            "major": "diatonic major, warm, resolved when the stage plan asks for return",
            "minor": "minor, tense, with release into the hook",
            "ambiguous": "modal/ambiguous, suspended, with unresolved color",
        }[mode],
        rationale=rationale,
        stage_directions=stage_directions,
        derived_from_stage_plan=True,
        ordinal_proxy=True,
        tempo_bucket=tempo_bucket,
    )


def validate_plan(raw: dict[str, Any], brief: AnimeBrief, require_lyrics: bool = False) -> MusicPlan:
    if "sections" in raw or "stage_directions" in raw:
        return validate_stage_plan(raw, brief, require_lyrics=require_lyrics)
    tempo = raw.get("tempo_range")
    if not isinstance(tempo, dict):
        raise ValueError("plan.tempo_range must be an object with min/max")
    tempo_min = int(tempo["min"])
    tempo_max = int(tempo["max"])
    if tempo_min > tempo_max:
        tempo_min, tempo_max = tempo_max, tempo_min
    if not 40 <= tempo_min <= 220 or not 40 <= tempo_max <= 220:
        raise ValueError("tempo_range must stay within 40-220 BPM")

    mode = str(raw["mode"]).lower()
    if mode not in {"major", "minor", "ambiguous"}:
        raise ValueError("mode must be one of: major, minor, ambiguous")

    arc = []
    for idx, item in enumerate(raw["arc"]):
        active = normalize_instruments(item.get("active_instruments", item.get("arrangement", {}).get("active_instruments", [])))
        valence = round(clamp(affect_float(item["valence"], "valence")), 3)
        arousal = round(clamp(affect_float(item["arousal"], "arousal")), 3)
        segment = PlanSegment(
            label=normalize_segment_label(item.get("label", f"segment_{idx + 1}"), idx),
            narrative_function=str(item["narrative_function"]),
            bars=max(1, min(16, int(item["bars"]))),
            valence=valence,
            arousal=arousal,
            active_instruments=active or default_active_instruments(arousal),
            rhythmic_density=normalize_density(
                item.get("rhythmic_density", item.get("arrangement", {}).get("rhythmic_density", "steady")),
                arousal,
            ),
            harmonic_color=normalize_harmonic_color(
                item.get("harmonic_color", item.get("arrangement", {}).get("harmonic_color", "neutral")),
                valence,
            ),
            motif_role=normalize_motif_role(
                item.get("motif_role", item.get("arrangement", {}).get("motif_role", "develop")),
                arousal,
            ),
            arrangement_reason=str(item.get("arrangement_reason", item.get("arrangement", {}).get("reason", ""))),
        )
        arc.append(segment)
    if not 2 <= len(arc) <= 5:
        raise ValueError("plan.arc must contain 2-5 segments")
    lyrics = validate_lyrics(raw, arc, require_lyrics=require_lyrics)

    raw_hints = raw.get("instrumentation_hints", [])
    if isinstance(raw_hints, str):
        raw_hints = [raw_hints]
    hints = [str(item).strip().lower() for item in raw_hints if str(item).strip()]
    if not hints:
        raise ValueError("instrumentation_hints must contain at least one hint")

    return MusicPlan(
        title=str(raw["title"]),
        source_brief_title=str(raw.get("source_brief_title", brief.title_working)),
        genre_tone=str(raw["genre_tone"]),
        target_emotion=str(raw["target_emotion"]),
        valence=round(clamp(affect_float(raw["valence"], "valence")), 3),
        arousal=round(clamp(affect_float(raw["arousal"], "arousal")), 3),
        mode=mode,
        tempo_range={"min": tempo_min, "max": tempo_max},
        arc=arc,
        main_motif=validate_main_motif(raw),
        lyrics=lyrics,
        instrumentation_hints=hints[:8],
        chord_tendency=str(raw["chord_tendency"]),
        rationale=str(raw["rationale"]),
    )


SYSTEM_PROMPT = """You are a local anime opening music director for a proof-of-concept AI Composer.
Given an original fictional anime brief, produce a compact natural-language stage plan for the OP.
Use language and story understanding. Do not invent precise numeric music targets such as BPM, key, mode,
valence, or arousal; deterministic project code derives those numbers later.
Internal rationale should stay English, but the produced lyric lines must be original Japanese.
Do not reference any real anime, real songs, lyrics, or copyrighted characters."""


def build_kikaku_plan_prompt(brief: AnimeBrief, include_lyrics: bool = False, retry_note: str = "") -> str:
    lyric_schema = ""
    lyric_constraints = ""
    has_key_scenes = bool(brief.key_scenes_jp)
    inference_source = "the whole KIKAKU JSON, including arasuji_jp, themes_jp, key_scenes_jp, sekkai_jp, and characters_jp"
    if not has_key_scenes:
        inference_source = "the whole KIKAKU JSON, including arasuji_jp, themes_jp, sekkai_jp, and characters_jp"
    if include_lyrics:
        lyric_schema = ""","lyrics":[{"segment_label":"matching section label","text_japanese":"original Japanese line","reading_kana":"kana reading"}]"""
        lyric_constraints = """
- HARD lyric rule: one or two compact ORIGINAL Japanese lines per arc segment; Japanese text only, kana reading only, no romaji.
- Length budget for ACE-Step: write a short OP excerpt that can be sung completely in 60-90 seconds.
- Keep the whole top-level lyrics array to 6-8 sung lines total, each line short enough for one vocal phrase; avoid long multi-clause lines.
- Put lyrics in the top-level "lyrics" array, never inside section objects.
- Keep lyric lines compact but singable; do not write full TV-size lyrics.
- High-freedom lyric rule: read the whole kikaku, then write a fresh anime-OP lyric that feels inspired by the story's
  emotional premise. Do NOT summarize the plot, list setting nouns, or mechanically select keywords from the brief.
- Avoid copying distinctive phrases from any brief field. Use title/core proper nouns only sparingly when musically
  necessary; prefer newly invented metaphors, vows, sensory images, and emotional motion over direct story labels.
- The lyrics should sound like a song first, not a synopsis or character/setting inventory."""
    retry_block = f"\nPREVIOUS OUTPUT FAILED VALIDATION: {retry_note}\nFix that exactly.\n" if retry_note else ""
    brief_json = {
        "schema": brief.schema,
        "dataset_slug": brief.slug,
        "working_title_romaji": brief.title_working,
        "working_slug_from_title_jp": brief.title_romaji_slug,
        "title_jp": brief.title_jp,
        "title_reading": brief.title_reading,
        "genre": brief.genre,
        "logline_jp": brief.logline_jp,
        "sekkai_jp": brief.sekkai_jp,
        "arasuji_jp": brief.arasuji_jp,
        "characters_jp": brief.characters_jp,
        "themes_jp": brief.themes_jp,
        "planner_note": brief.planner_note,
    }
    if has_key_scenes:
        brief_json["key_scenes_jp"] = brief.key_scenes_jp
    return f"""Create a natural-language stage plan for a 60-90 second Japanese anime opening theme.

You are reading a Japanese kikaku-sho. It intentionally does NOT provide the OP's emotion arc, tempo,
key/mode, or arrangement answer. You must infer all music-side decisions from {inference_source},
but describe them in words only.

KIKAKU JSON:
```json
{json.dumps(brief_json, ensure_ascii=False, separators=(",", ":"))}
```
{retry_block}

Return ONLY compact JSON with keys:
title, source_brief_title="{brief.title_working}", genre_tone, op_concept,
sections[{{label,role,stage_direction,instrumentation,density,color,is_climax}}],
rationale{lyric_schema}.

Constraints:
- INFER the OP plan autonomously. Do not claim the brief supplied arc/tempo/key; it did not.
- sections must contain 3 or 4 natural-language sections in OP order.
- Each section must state: story role, emotional movement, instrument density/sparseness, which instruments enter/leave,
  and whether it is the climax/hook.
- Exactly one section should be the main climax/hook with is_climax=true.
- Do NOT output numeric fields or exact targets: no BPM, no key, no mode, no tempo_range, no valence, no arousal,
  no scale degrees, no bar counts.
- Use concrete instrument words where possible: brass, distorted guitar, synth, piano, strings, acoustic, bass, drums.
{lyric_constraints}
- Return rationale in English, explicitly tying the stage plan to the whole brief without turning the lyrics into a synopsis.
- Do not reference real anime, real songs, or copyrighted works."""


def build_plan_prompt(brief: AnimeBrief, include_lyrics: bool = False, retry_note: str = "") -> str:
    if brief.schema == "kikaku_v1":
        return build_kikaku_plan_prompt(brief, include_lyrics=include_lyrics, retry_note=retry_note)
    lyric_schema = ""
    lyric_constraints = ""
    if include_lyrics:
        lyric_schema = ""","lyrics":[{"segment_label":"matching section label","text_japanese":"original Japanese line","reading_kana":"kana reading"}]"""
        lyric_constraints = """
- HARD lyric rule: one or two compact ORIGINAL Japanese lines per arc segment; Japanese text only, kana reading only, no romaji.
- Length budget for ACE-Step: write a short OP excerpt that can be sung completely in 60-90 seconds.
- Keep the whole top-level lyrics array to 6-8 sung lines total, each line short enough for one vocal phrase; avoid long multi-clause lines.
- Put lyrics in the top-level "lyrics" array, never inside section objects.
- Keep lyric lines compact but singable; do not write full TV-size lyrics."""
    retry_block = f"\nPREVIOUS OUTPUT FAILED VALIDATION: {retry_note}\nFix that exactly.\n" if retry_note else ""
    brief_json = {
        "title": brief.title_working,
        "genre": brief.genre,
        "tone": brief.tone,
        "synopsis": brief.synopsis,
        "characters": brief.main_characters,
        "emotional_arc": brief.emotional_arc_intended,
        "notes": brief.notes,
    }
    return f"""Create a natural-language stage plan for a 60-90 second anime opening theme.

BRIEF JSON:
```json
{json.dumps(brief_json, ensure_ascii=False, separators=(",", ":"))}
```
{retry_block}

Return ONLY compact JSON with keys:
title, source_brief_title="{brief.title_working}", genre_tone, op_concept,
sections[{{label,role,stage_direction,instrumentation,density,color,is_climax}}],
rationale{lyric_schema}.

Constraints:
- sections must contain 3 or 4 natural-language sections in OP order.
- Each section must state: story role, emotional movement, instrument density/sparseness, which instruments enter/leave,
  and whether it is the climax/hook.
- Exactly one section should be the main climax/hook with is_climax=true.
- Do NOT output numeric fields or exact targets: no BPM, no key, no mode, no tempo_range, no valence, no arousal,
  no scale degrees, no bar counts.
- Use concrete instrument words where possible: brass, distorted guitar, synth, piano, strings, acoustic, bass, drums.
{lyric_constraints}
- Return rationale in English, explicitly tying the stage plan to the brief.
- Do not reference real anime, real songs, or copyrighted works."""


def story_to_plan(
    brief: AnimeBrief,
    endpoint: str = DEFAULT_ENDPOINT,
    model: str = DEFAULT_MODEL,
    max_tokens: int = 850,
    include_lyrics: bool | None = None,
) -> tuple[MusicPlan, str, float]:
    if include_lyrics is None:
        include_lyrics = os.environ.get("AICOMPOSER_INCLUDE_LYRICS", "0") == "1"
    if include_lyrics:
        # The resident Qwen vLLM node is commonly started with a conservative
        # context window. Keep the lyric-bearing planner response compact enough
        # to avoid OpenAI-compatible 400s before validation can run.
        max_tokens = max(max_tokens, 760)
    safe_max_tokens = int(os.environ.get("AICOMPOSER_PLANNER_SAFE_MAX_TOKENS", "850"))
    max_tokens = min(max_tokens, safe_max_tokens)
    client = OpenAI(base_url=endpoint, api_key="EMPTY")
    retry_note = ""
    last_raw_text = ""
    start = time.time()
    attempts = 2
    for attempt in range(attempts):
        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": build_plan_prompt(brief, include_lyrics=include_lyrics, retry_note=retry_note)},
            ],
            temperature=0,
            max_tokens=max_tokens,
        )
        last_raw_text = response.choices[0].message.content or ""
        try:
            raw_json = extract_json(last_raw_text)
            if "sections" not in raw_json and "stage_directions" not in raw_json:
                raise ValueError("LLM returned legacy numeric plan; expected natural-language sections")
            plan = validate_stage_plan(raw_json, brief, require_lyrics=include_lyrics)
            return plan, last_raw_text, time.time() - start
        except ValueError as exc:
            if attempt + 1 >= attempts:
                raise
            retry_note = str(exc)
    raise ValueError(f"could not produce a valid plan:\n{last_raw_text}")


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate a story-derived music plan with local Qwen.")
    parser.add_argument("--brief", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--raw-out", type=Path)
    parser.add_argument("--endpoint", default=DEFAULT_ENDPOINT)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--max-tokens", type=int, default=850)
    parser.add_argument("--include-lyrics", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    brief = load_brief(args.brief)
    plan, raw_text, elapsed = story_to_plan(
        brief=brief,
        endpoint=args.endpoint,
        model=args.model,
        max_tokens=args.max_tokens,
        include_lyrics=args.include_lyrics,
    )
    payload = asdict(plan)
    write_json(args.out, payload)
    if args.raw_out:
        write_json(args.raw_out, {"raw_response": raw_text})
    print(
        json.dumps(
            {
                "plan_json": str(args.out),
                "title": plan.title,
                "mode": plan.mode,
                "tempo_range": plan.tempo_range,
                "arc_arousal": [segment.arousal for segment in plan.arc],
                "arrangement": [
                    {
                        "label": segment.label,
                        "active_instruments": segment.active_instruments,
                        "rhythmic_density": segment.rhythmic_density,
                        "harmonic_color": segment.harmonic_color,
                        "motif_role": segment.motif_role,
                    }
                    for segment in plan.arc
                ],
                "main_motif": asdict(plan.main_motif),
                "lyric_mora_counts": [count_mora(line.reading_kana) for line in plan.lyrics],
                "instrumentation_hints": plan.instrumentation_hints,
                "elapsed_sec": round(elapsed, 3),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
