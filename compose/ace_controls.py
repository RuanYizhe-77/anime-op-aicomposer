"""Constrained ACE-Step control selection and rendering.

The dictionaries here define the legal creative control surface. The LLM may
choose IDs from these dictionaries, while this module validates, clamps, and
renders those IDs into ACE-Step caption/lyric strings.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any


VOCAL_PROFILES: dict[str, str] = {
    "clear_female_lead": "clear Japanese female lead vocal",
    "airy_female_lead": "airy Japanese female lead vocal",
    "intimate_lead": "intimate Japanese lead vocal",
    "urgent_lead": "urgent Japanese lead vocal",
    "anthemic_dual_lead": "anthemic Japanese lead vocal with light backing responses",
    "power_female_lead": "powerful Japanese female lead vocal",
    "soft_female_lead": "soft Japanese female lead vocal",
    "clear_male_lead": "clear Japanese male lead vocal",
    "warm_male_lead": "warm Japanese male lead vocal",
    "low_male_lead": "lower-register Japanese male lead vocal",
    "androgynous_lead": "androgynous Japanese lead vocal",
    "duet_male_female": "Japanese male and female duet lead vocals",
    "group_unison": "Japanese group unison vocals with a clear lead line",
}

MIX_PROFILES: dict[str, str] = {
    "warm_spacious": "warm, spacious, pleasant modern production",
    "clear_rock": "high-energy but clear modern band production",
    "nocturnal_sparse": "restrained nocturnal production with subtle eerie accents",
    "bright_pop": "bright modern pop-rock production with crisp drums",
    "cinematic_dense": "cinematic full-band production with wide chorus lift",
    "piano_rock": "piano-led modern rock production with steady drums",
    "electro_rock": "electronic rock production with synth bass and punchy drums",
    "orchestral_rock": "orchestral rock production with strings and distorted guitar",
    "idol_pop_bright": "bright idol-pop production with tight rhythm and clean vocal mix",
    "shoegaze_haze": "hazy guitar-pop production with wide reverb and soft edges",
    "acoustic_warm": "warm acoustic band production with gentle percussion",
    "synthwave_drive": "driving synthwave pop-rock production with pulsing bass",
    "breakbeat_urgent": "urgent breakbeat rock production with aggressive drum motion",
    "jazz_pop_light": "light jazz-pop production with piano, bass, and brushed drums",
    "ambient_mystery": "ambient mystery production with sparse piano and distant textures",
}

SECTION_DESCRIPTORS: dict[str, str] = {
    "restrained": "restrained",
    "gentle_sparse": "gentle and sparse",
    "warm_luminous": "warm, luminous",
    "rising": "rising",
    "driving": "driving",
    "cold_uncanny": "cold, uncanny",
    "anthemic_peak": "anthemic, explosive, energy peak",
    "bright_release": "bright release",
    "whispered_opening": "whispered, intimate opening",
    "lonely_space": "lonely, spacious",
    "tense_pulse": "tense, pulsing",
    "mysterious_swell": "mysterious, swelling",
    "sparkling_motion": "sparkling, in motion",
    "heroic_lift": "heroic lift",
    "bittersweet_lift": "bittersweet lift",
    "gentle_release": "gentle emotional release",
    "chaotic_surge": "chaotic surge",
    "decisive_climax": "decisive climax, energy peak",
    "afterglow": "soft afterglow",
}

SECTION_TAG_STYLES: dict[str, str] = {
    "simple": "plain ACE tags such as [Verse] and [Chorus]",
    "descriptive": "ACE tags with short English descriptors",
}

HOOK_POLICIES: dict[str, dict[str, str]] = {
    "no_forced_repeat": {
        "caption": "natural chorus hook without forced lyric repetition",
        "description": "Keep plan lyric lines in order with no extra hook repeat.",
    },
    "repeat_first_chorus_line": {
        "caption": "short chorus hook repeats the first chorus line",
        "description": "Append the first chorus lyric line at the end of the chorus.",
    },
    "repeat_last_chorus_line": {
        "caption": "short chorus hook repeats the last chorus line",
        "description": "Append the last chorus lyric line at the end of the chorus.",
    },
    "short_hook_only": {
        "caption": "compact repeated chorus hook",
        "description": "Use only the first chorus lyric line and repeat it.",
    },
}

KEYSCALE_CANDIDATES: tuple[str, ...] = (
    "C major",
    "G major",
    "D major",
    "A major",
    "E major",
    "F major",
    "Bb major",
    "Eb major",
    "B major",
    "A minor",
    "E minor",
    "B minor",
    "D minor",
    "F# minor",
    "F minor",
    "C minor",
    "G minor",
    "C# minor",
    "G# minor",
)

MODEL_VARIANTS: dict[str, str] = {
    "turbo": "ACE-Step v1.5 turbo",
    "sft": "ACE-Step v1.5 SFT",
}

FORBIDDEN_REFERENCE_RE = re.compile(
    r"\b("
    r"naruto|one\s*piece|dragon\s*ball|pokemon|pokémon|sailor\s*moon|demon\s*slayer|"
    r"attack\s*on\s*titan|jujutsu\s*kaisen|evangelion|ghibli|disney|netflix|sony|"
    r"universal|mappa|ufotable|kyoto\s*animation"
    r")\b",
    flags=re.IGNORECASE,
)

CJK_RE = re.compile(r"[\u3040-\u30ff\u3400-\u9fff]")
SECTION_TAG_RE = re.compile(
    r"^\[(Intro|Verse(?:\s+\d+)?|Pre-Chorus|Chorus|Final Chorus|Bridge|Outro|Instrumental|Hook)(?:\s*-\s*[^\]]*)?\]$"
)


@dataclass(frozen=True)
class AceControlValidation:
    selected_controls: dict[str, Any]
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.errors


def allowed_control_dictionaries() -> dict[str, Any]:
    return {
        "vocal_profiles": VOCAL_PROFILES,
        "mix_profiles": MIX_PROFILES,
        "section_descriptors": SECTION_DESCRIPTORS,
        "section_tag_styles": SECTION_TAG_STYLES,
        "hook_policies": HOOK_POLICIES,
        "keyscale_candidates": list(KEYSCALE_CANDIDATES),
        "model_variants": MODEL_VARIANTS,
    }


def contains_cjk(text: str) -> bool:
    return bool(CJK_RE.search(text))


def has_forbidden_reference(text: str) -> bool:
    return bool(FORBIDDEN_REFERENCE_RE.search(text))


def _segment_count(plan: Any) -> int:
    return len(getattr(plan, "arc", []) or [])


def validate_ace_control_selection(selection: dict[str, Any], plan: Any, lyric_strategy: str) -> AceControlValidation:
    errors: list[str] = []
    warnings: list[str] = []
    selected = dict(selection or {})

    for key, legal in (
        ("vocal_profile_id", VOCAL_PROFILES),
        ("mix_profile_id", MIX_PROFILES),
        ("section_tag_style", SECTION_TAG_STYLES),
        ("hook_policy", HOOK_POLICIES),
    ):
        value = str(selected.get(key, "")).strip()
        if value not in legal:
            errors.append(f"{key} must be one of {sorted(legal)}")
        selected[key] = value

    descriptors = selected.get("section_descriptor_ids")
    if not isinstance(descriptors, list):
        errors.append("section_descriptor_ids must be a list")
        descriptors = []
    descriptors = [str(item).strip() for item in descriptors]
    if len(descriptors) != _segment_count(plan):
        errors.append(f"section_descriptor_ids must contain {_segment_count(plan)} items")
    for item in descriptors:
        if item not in SECTION_DESCRIPTORS:
            errors.append(f"unknown section_descriptor_id: {item}")
    selected["section_descriptor_ids"] = descriptors

    keyscale = str(selected.get("keyscale", "")).strip()
    if keyscale not in KEYSCALE_CANDIDATES:
        errors.append(f"keyscale must be one of {list(KEYSCALE_CANDIDATES)}")
    selected["keyscale"] = keyscale

    tempo_range = getattr(plan, "tempo_range", {}) or {}
    try:
        bpm = int(selected.get("bpm"))
    except (TypeError, ValueError):
        errors.append("bpm must be an integer")
        bpm = int(tempo_range.get("min", 120))
    min_bpm = int(tempo_range.get("min", bpm))
    max_bpm = int(tempo_range.get("max", bpm))
    clamped = max(min_bpm, min(max_bpm, bpm))
    if clamped != bpm:
        warnings.append(f"bpm clamped from {bpm} to {clamped}")
    selected["bpm"] = clamped

    phrases = selected.get("caption_extra_phrases", [])
    if phrases is None:
        phrases = []
    if not isinstance(phrases, list):
        errors.append("caption_extra_phrases must be a list")
        phrases = []
    clean_phrases: list[str] = []
    for phrase in phrases[:3]:
        text = str(phrase).strip()
        if not text:
            continue
        if contains_cjk(text):
            errors.append("caption_extra_phrases must be English/CJK-free")
            continue
        if has_forbidden_reference(text):
            errors.append("caption_extra_phrases contain a real anime/song/company reference")
            continue
        clean_phrases.append(text.rstrip("."))
    selected["caption_extra_phrases"] = clean_phrases
    selected["lyric_strategy"] = lyric_strategy

    return AceControlValidation(selected_controls=selected, errors=errors, warnings=warnings)


def base_section_role(index: int, total: int, label: str) -> str:
    lowered = label.lower()
    if "intro" in lowered:
        return "Intro"
    if "outro" in lowered or "ending" in lowered:
        return "Outro"
    if "bridge" in lowered:
        return "Bridge"
    if "pre_chorus" in lowered or "pre-chorus" in lowered:
        return "Pre-Chorus"
    if "chorus" in lowered or "hook" in lowered:
        return "Chorus"
    if index == 0:
        return "Intro"
    if total >= 4 and index == total - 2:
        return "Pre-Chorus"
    if index == total - 1:
        return "Chorus"
    return "Verse"


def render_section_tag(index: int, total: int, segment: Any, tag_style: str, descriptor_id: str) -> str:
    role = base_section_role(index, total, str(getattr(segment, "label", "")))
    if tag_style == "simple":
        return f"[{role}]"
    descriptor = SECTION_DESCRIPTORS[descriptor_id]
    return f"[{role} - {descriptor}]"


def render_caption(
    *,
    plan: Any,
    conditions: Any,
    selected_controls: dict[str, Any],
    lyric_strategy: str,
    verbatim_suffix: str,
) -> str:
    hints = [
        str(item).strip()
        for item in (getattr(conditions, "instrumentation_hints", ()) or getattr(plan, "instrumentation_hints", ()) or ())
        if str(item).strip() and not contains_cjk(str(item))
    ]
    segment_phrases: list[str] = []
    descriptors = selected_controls["section_descriptor_ids"]
    total = _segment_count(plan)
    for idx, segment in enumerate(getattr(plan, "arc", []) or []):
        role = base_section_role(idx, total, str(getattr(segment, "label", ""))).lower()
        segment_phrases.append(f"{role} {SECTION_DESCRIPTORS[descriptors[idx]]}")

    parts = [
        "Japanese anime opening",
        VOCAL_PROFILES[selected_controls["vocal_profile_id"]],
        MIX_PROFILES[selected_controls["mix_profile_id"]],
    ]
    if hints:
        parts.append("arrangement with " + ", ".join(hints[:6]))
    if segment_phrases:
        parts.append("dynamic structure with " + "; ".join(segment_phrases))
    parts.append(HOOK_POLICIES[selected_controls["hook_policy"]]["caption"])
    parts.extend(selected_controls.get("caption_extra_phrases", []))

    caption = ", ".join(parts).strip().rstrip(".") + ". Language: Japanese."
    if lyric_strategy != "text" and verbatim_suffix not in caption:
        caption += verbatim_suffix
    return caption


def apply_hook_policy(lines: list[str], policy: str, is_chorus: bool) -> list[str]:
    if not is_chorus or not lines:
        return lines
    if policy == "no_forced_repeat":
        return lines
    if policy == "repeat_first_chorus_line":
        hook = lines[0]
        return lines if hook in lines[1:] else [*lines, hook]
    if policy == "repeat_last_chorus_line":
        hook = lines[-1]
        return lines if len(lines) > 1 and hook in lines[:-1] else [*lines, hook]
    if policy == "short_hook_only":
        hook = lines[0]
        return [hook, hook]
    return lines


def validate_rendered_caption(caption: str) -> list[str]:
    errors: list[str] = []
    if contains_cjk(caption):
        errors.append("caption must be English/CJK-free")
    if "Language: Japanese" not in caption:
        errors.append('caption must include "Language: Japanese"')
    if has_forbidden_reference(caption):
        errors.append("caption contains a real anime/song/company reference")
    return errors


def validate_structure_tags(lyrics: str) -> list[str]:
    errors: list[str] = []
    tags = [line.strip() for line in lyrics.splitlines() if line.strip().startswith("[")]
    if not tags:
        return ["lyrics must contain ACE structure tags"]
    for tag in tags:
        if not SECTION_TAG_RE.match(tag):
            errors.append(f"invalid ACE structure tag: {tag}")
    return errors
