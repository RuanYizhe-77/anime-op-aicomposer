"""Run the live ACE-Step audio gacha/revise loop.

This is Task 2 after the A100 bf16 feasibility probe: generate full-song WAV
candidates, select by the deterministic audio objective reviewer, keep elitism,
revise ACE-Step inputs only, and save the evidence chain.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import time
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", "/tmp/aicomposer_matplotlib")

import matplotlib

matplotlib.use("Agg")
import librosa
import matplotlib.pyplot as plt
import numpy as np
try:
    from openai import OpenAI
except ModuleNotFoundError:  # pragma: no cover - env-dependent fallback.
    from compose.llm_client import OpenAI

from compose.acestep_audio import AudioGenerationConditions, AudioSummary
from compose.ace_input_examples import FEWSHOT_PATH, get_acestep_fewshot_text
from compose.ace_controls import (
    KEYSCALE_CANDIDATES,
    MODEL_VARIANTS,
    apply_hook_policy,
    allowed_control_dictionaries,
    has_forbidden_reference,
    render_caption as render_ace_caption,
    render_section_tag as render_ace_section_tag,
    validate_ace_control_selection,
    validate_rendered_caption,
    validate_structure_tags,
)
from compose.conditions import plan_to_conditions
from compose.generate import GenerationConditions, generate
from compose.name import name_track
from compose.plan import DEFAULT_ENDPOINT, DEFAULT_MODEL, MusicPlan, PlanSegment, load_brief, story_to_plan
from evaluation.report_subjective_top3 import export_subjective_top3_artifacts
from review.objective import ObjectivePlan, audio_objective_score, json_default
from review.lyric_alignment import lyric_lines_from_ace_lyrics, run_lyric_alignment
from review.subjective import describe_audio_with_qwen2_audio


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=json_default) + "\n", encoding="utf-8")


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def copy_if_exists(src: Path, dst: Path) -> None:
    if src.exists():
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dst)


def extract_json(text: str) -> dict[str, Any]:
    fenced = re.findall(r"```json\s*(.*?)```", text, flags=re.DOTALL)
    candidates = fenced if fenced else re.findall(r"\{.*\}", text, flags=re.DOTALL)
    for candidate in candidates:
        try:
            return json.loads(candidate.strip())
        except json.JSONDecodeError:
            continue
    raise ValueError(f"could not parse JSON from model output:\n{text}")


def keyscale_for_mode(mode: str) -> str:
    if mode == "major":
        return "C major"
    if mode == "minor":
        return "F# minor"
    return "D minor"


VERBATIM_LYRIC_SUFFIX = (
    " Lyrics-forward mix. The lead vocal should clearly sing the supplied Japanese "
    "lyrics verbatim, with intelligible syllables, no paraphrased words, and the "
    "chorus hook repeated exactly as written."
)

LYRIC_STRATEGY_NOTES = {
    "text": "Use plan text_japanese as ACE lyric lines; historical baseline.",
    "text_verbatim": "Use plan text_japanese as ACE lyric lines plus explicit verbatim-lyrics caption pressure.",
    "kana": "Use repaired reading_kana as ACE lyric lines; keep descriptive section tags.",
    "kana_verbatim": "Use repaired reading_kana plus explicit verbatim-lyrics caption pressure.",
    "kana_simple_tags": "Use repaired reading_kana with simple section tags and verbatim caption pressure.",
    "kana_short_hook": "Use shorter repaired-kana lyric density with a repeated chorus hook.",
}

READING_REPAIR_PATTERNS = (
    {
        "surface": "夜霧",
        "wrong_patterns": ("よぼり",),
        "replacement": "よぎり",
    },
    {
        "surface": "鋼",
        "wrong_patterns": ("こう の", "こうの", "こう "),
        "replacement": "はがねの",
    },
    {
        "surface": "器",
        "wrong_patterns": ("きをを", "き を", "きを"),
        "replacement": "うつわを",
    },
)


def lyric_strategy_note(style: str) -> str:
    return LYRIC_STRATEGY_NOTES.get(style, f"Custom ACE lyric strategy: {style}")


def descriptor_for_segment(segment: PlanSegment) -> str:
    label = segment.label.lower().replace("_", " ")
    if any(token in label for token in ("chorus", "hook", "climax", "launch")) or segment.arousal >= 0.78:
        if segment.valence >= 0:
            return "warm, luminous"
        return "anthemic, explosive"
    if any(token in label for token in ("reveal", "fog", "mystery")):
        return "cold, uncanny"
    if segment.arousal >= 0.55:
        return "rising"
    if segment.valence >= 0.25:
        return "gentle, restrained"
    return "restrained"


def section_tag(index: int, total: int, segment: PlanSegment) -> str:
    descriptor = descriptor_for_segment(segment)
    label = segment.label.lower()
    if "intro" in label:
        return "[Intro]"
    if "outro" in label or "ending" in label:
        return "[Outro]"
    if "pre_chorus" in label or "pre-chorus" in label or "bridge" in label:
        return f"[Pre-Chorus - {descriptor}]"
    if "chorus" in label or "hook" in label:
        return f"[Chorus - {descriptor}]"
    if index == 0:
        return "[Intro]"
    if total >= 4 and index == total - 2:
        return f"[Pre-Chorus - {descriptor}]"
    if index == total - 1:
        return f"[Chorus - {descriptor}]"
    return f"[Verse - {descriptor}]"


def simple_section_tag(index: int, total: int, segment: PlanSegment) -> str:
    label = segment.label.lower()
    if "intro" in label:
        return "[Intro]"
    if "outro" in label or "ending" in label:
        return "[Outro]"
    if "pre_chorus" in label or "pre-chorus" in label or "bridge" in label:
        return "[Pre-Chorus]"
    if "chorus" in label or "hook" in label:
        return "[Chorus]"
    if index == 0:
        return "[Intro]"
    if total >= 4 and index == total - 2:
        return "[Pre-Chorus]"
    if index == total - 1:
        return "[Chorus]"
    return "[Verse]"


def normalize_kana_text(text: str) -> str:
    return re.sub(r"\s+", "", text.strip())


def repair_known_reading(surface: str, reading: str) -> str:
    repaired = reading
    for rule in READING_REPAIR_PATTERNS:
        if rule["surface"] not in surface:
            continue
        for pattern in rule["wrong_patterns"]:
            if pattern not in repaired:
                continue
            repaired = repaired.replace(pattern, rule["replacement"], 1)
            break
    return repaired


def has_kanji(text: str) -> bool:
    return bool(re.search(r"[\u4e00-\u9fff]", text))


def contains_cjk(text: str) -> bool:
    return bool(re.search(r"[\u3040-\u30ff\u3400-\u9fff]", text))


LYRIC_LITERAL_ALLOWLIST = {
    "夜明け",
    "小さな",
    "群れ",
    "未来",
    "希望",
    "光",
    "心",
    "力",
    "声",
    "海",
    "波",
    "風",
    "翼",
    "星",
    "闇",
    "夢",
    "道",
    "明日",
    "世界",
    "仲間",
}

QUOTE_TERM_RE = re.compile(r"[『「]([^』」]{2,})[』」]")
JP_SPLIT_RE = re.compile(r"[\s、。・,.!！?？:：;；/／|｜（）()［］\[\]{}]+")


def normalize_literal_text(text: str) -> str:
    return re.sub(r"[\s、。・,.!！?？:：;；/／|｜（）()［］\[\]{}『』「」'\"=＝]", "", str(text))


def add_literal_term(terms: set[str], term: Any, *, min_len: int = 3) -> None:
    normalized = normalize_literal_text(str(term))
    if not normalized or normalized in LYRIC_LITERAL_ALLOWLIST:
        return
    if len(normalized) < min_len:
        return
    terms.add(normalized)


def literal_lyric_guard_terms(brief: dict[str, Any] | None) -> set[str]:
    if not brief or brief.get("schema") != "kikaku_v1":
        return set()
    terms: set[str] = set()
    title = str(brief.get("title_jp", ""))
    add_literal_term(terms, title)
    for part in JP_SPLIT_RE.split(title.replace("の", " ")):
        add_literal_term(terms, part)
    title_reading = str(brief.get("title_reading", ""))
    add_literal_term(terms, title_reading)
    for character in brief.get("characters_jp", []) or []:
        if not isinstance(character, dict):
            continue
        name = str(character.get("name_jp", ""))
        base_name = re.sub(r"[（(].*?[）)]", "", name)
        add_literal_term(terms, base_name, min_len=2)
        for part in JP_SPLIT_RE.split(base_name):
            add_literal_term(terms, part, min_len=2)
    fields: list[Any] = [
        brief.get("logline_jp", ""),
        brief.get("sekkai_jp", ""),
        brief.get("arasuji_jp", ""),
        brief.get("production_note_jp", ""),
        *(brief.get("themes_jp", []) or []),
        *(brief.get("key_scenes_jp", []) or []),
    ]
    for value in fields:
        for match in QUOTE_TERM_RE.findall(str(value)):
            add_literal_term(terms, match)
            if "魚群" in match:
                add_literal_term(terms, "魚群", min_len=2)
    return terms


def literal_lyric_term_hits(lyrics: str, brief: dict[str, Any] | None) -> list[str]:
    body = normalize_literal_text(lyrics)
    hits = [term for term in literal_lyric_guard_terms(brief) if term and term in body]
    return sorted(set(hits), key=lambda item: (-len(item), item))


def lyrics_are_kana_only(lyrics: str) -> bool:
    body_lines: list[str] = []
    for raw_line in lyrics.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("["):
            continue
        body_lines.append(line)
    body = "".join(body_lines)
    body = re.sub(r"[\s、。・,.!！?？ーｰ~〜\-\[\]\(\)（）]", "", body)
    return bool(body) and bool(re.search(r"[\u3040-\u30ff]", body)) and not has_kanji(body)


SECTION_TAG_RE = re.compile(
    r"(\[(?:Intro|Verse|Pre-Chorus|Chorus|Final Chorus|Bridge|Outro|Instrumental|Hook)[^\]\n]*\])",
    flags=re.IGNORECASE,
)


def normalize_section_tag_lines(lyrics: str) -> str:
    """Split ACE structure tags from inline lyric text without changing words."""

    out: list[str] = []
    for raw_line in lyrics.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        for part in SECTION_TAG_RE.split(line):
            part = part.strip()
            if part:
                out.append(part)
    return "\n".join(out).strip() + ("\n" if out else "")


def line_text_for_ace(line: Any, lyric_style: str) -> str:
    if lyric_style.startswith("kana"):
        reading = repair_known_reading(str(line.text_japanese), str(line.reading_kana))
        normalized = normalize_kana_text(reading)
        if normalized:
            return normalized
    return str(line.text_japanese).strip()


def lyrics_from_plan(
    plan: MusicPlan,
    lyric_style: str = "text",
    selected_controls: dict[str, Any] | None = None,
) -> str:
    grouped: dict[str, list[str]] = {}
    for line in plan.lyrics:
        text = line_text_for_ace(line, lyric_style)
        if text:
            grouped.setdefault(line.segment_label, []).append(text)

    parts: list[str] = []
    total = len(plan.arc)
    tag_style = str((selected_controls or {}).get("section_tag_style") or "")
    descriptor_ids = list((selected_controls or {}).get("section_descriptor_ids") or [])
    hook_policy = str((selected_controls or {}).get("hook_policy") or "repeat_first_chorus_line")
    for index, segment in enumerate(plan.arc):
        lines = grouped.get(segment.label)
        if not lines:
            raise ValueError(
                f"lyrics missing segment {segment.label!r}; fixed lyric templates are disabled for evidence runs"
            )
        if selected_controls:
            tag = render_ace_section_tag(index, total, segment, tag_style, descriptor_ids[index])
        else:
            tag = (
                simple_section_tag(index, total, segment)
                if lyric_style in {"kana_simple_tags", "kana_short_hook"}
                else section_tag(index, total, segment)
            )
        if lyric_style == "kana_short_hook":
            lines = lines[:1]
        lines = apply_hook_policy(lines, hook_policy, tag.startswith("[Chorus"))
        parts.append(tag)
        parts.extend(lines[:4])
    return "\n".join(parts) + "\n"


def caption_from_plan(
    plan: MusicPlan,
    conditions: GenerationConditions,
    mutation_note: str = "",
    lyric_strategy: str = "text",
) -> str:
    hints = ", ".join(conditions.instrumentation_hints or tuple(plan.instrumentation_hints))
    arc_words = []
    for idx, segment in enumerate(plan.arc):
        role = "chorus" if idx == len(plan.arc) - 1 else "verse" if idx == 1 else segment.label.replace("_", " ")
        arc_words.append(f"{role} {descriptor_for_segment(segment)}")
    if "iyashikei" in plan.genre_tone.lower() or plan.valence > 0.35:
        vocal = "airy Japanese female lead vocal"
        mix = "warm, spacious, pleasant modern production"
    elif "mystery" in plan.genre_tone.lower() or "noir" in plan.genre_tone.lower():
        vocal = "intimate Japanese lead vocal"
        mix = "restrained nocturnal production with eerie accents"
    else:
        vocal = "urgent Japanese lead vocal"
        mix = "high-energy but clear modern production"
    mutation = f" {mutation_note.strip()}" if mutation_note else ""
    caption = (
        f"Japanese anime opening, {plan.genre_tone}, {plan.target_emotion}, {hints}, "
        f"{vocal}, dynamic structure with {'; '.join(arc_words)}, "
        f"memorable repeated chorus hook, {mix}.{mutation} Language: Japanese."
    )
    if lyric_strategy != "text" and VERBATIM_LYRIC_SUFFIX not in caption:
        caption += VERBATIM_LYRIC_SUFFIX
    return caption


def compact_brief_for_selector(brief: dict[str, Any]) -> dict[str, Any]:
    if brief.get("schema") == "kikaku_v1":
        return {
            "slug": brief.get("slug"),
            "title_jp": brief.get("title_jp"),
            "genre": brief.get("genre"),
            "logline_jp": brief.get("logline_jp"),
            "sekkai_jp": compact_text(str(brief.get("sekkai_jp", "")), 450),
            "arasuji_jp": compact_text(str(brief.get("arasuji_jp", "")), 700),
            "themes_jp": brief.get("themes_jp", []),
        }
    return {
        "id": brief.get("id"),
        "title": brief.get("title"),
        "prompt": compact_text(str(brief.get("prompt", brief)), 900),
    }


def validate_rendered_ace_inputs(caption: str, lyrics: str, lyric_strategy: str) -> list[str]:
    errors = validate_rendered_caption(caption)
    errors.extend(validate_structure_tags(lyrics))
    if lyric_strategy.startswith("kana") and has_kanji(lyrics):
        errors.append("lyrics contain kanji under kana lyric strategy")
    if not lyric_strategy.startswith("kana") and lyric_strategy != "text" and lyrics_are_kana_only(lyrics):
        errors.append("lyrics are kana-only under text_verbatim lyric strategy")
    if not lyric_lines_from_ace_lyrics(lyrics):
        errors.append("lyrics must contain at least one non-tag lyric line")
    if has_forbidden_reference(caption) or has_forbidden_reference(lyrics):
        errors.append("ACE inputs contain a real anime/song/company reference")
    return errors


def selector_payload(plan: MusicPlan, conditions: GenerationConditions) -> dict[str, Any]:
    return {
        "plan": compact_plan(plan),
        "generation_conditions": {
            "title": conditions.title,
            "mode": conditions.mode,
            "tempo_bpm": conditions.tempo_bpm,
            "valence": conditions.valence,
            "arousal": conditions.arousal,
            "instrumentation_hints": list(conditions.instrumentation_hints),
        },
    }


def _default_design_intent() -> dict[str, str]:
    return {"hook_phrase": "", "emotional_arc": "", "anime_op_role": ""}


def validate_ace_input_selection(
    selection: dict[str, Any],
    plan: MusicPlan,
    conditions: GenerationConditions,
    duration_sec: float,
    lyric_strategy: str = "text",
) -> dict[str, Any]:
    """Validate direct ACE-Step caption/lyrics/metadata selection."""

    errors: list[str] = []
    warnings: list[str] = []
    selected = dict(selection or {})

    caption = str(selected.get("caption", "")).strip()
    if not caption:
        errors.append("caption is required")
    elif "Language: Japanese" not in caption:
        caption = caption.rstrip(".") + ". Language: Japanese."
        warnings.append('caption missing "Language: Japanese"; appended deterministically')
    if caption and contains_cjk(caption):
        errors.append("caption must be English/CJK-free")
    if caption and has_forbidden_reference(caption):
        errors.append("caption contains a real anime/song/company reference")

    lyrics = normalize_section_tag_lines(str(selected.get("lyrics", "")).strip())
    if not lyrics:
        errors.append("lyrics are required")
    tag_errors = validate_structure_tags(lyrics)
    errors.extend(tag_errors)
    lyric_lines = [line.strip() for line in lyrics.splitlines() if line.strip() and not line.strip().startswith("[")]
    if not lyric_lines:
        errors.append("lyrics must contain at least one non-tag lyric line")
    elif not any(contains_cjk(line) for line in lyric_lines):
        errors.append("lyrics must contain at least one Japanese lyric line outside tags")
    if lyrics and has_forbidden_reference(lyrics):
        errors.append("lyrics contain a real anime/song/company reference")
    if lyric_strategy.startswith("kana") and has_kanji(lyrics):
        errors.append("lyrics contain kanji under kana ACE lyric strategy")
    if not lyric_strategy.startswith("kana") and lyric_strategy != "text" and lyrics_are_kana_only(lyrics):
        errors.append("lyrics are kana-only under text_verbatim lyric strategy")

    tempo_range = plan.tempo_range or {}
    try:
        bpm = int(selected.get("bpm"))
    except (TypeError, ValueError):
        bpm = int(conditions.tempo_bpm or tempo_range.get("min", 120))
        warnings.append(f"bpm missing/invalid; defaulted to {bpm}")
    min_bpm = int(tempo_range.get("min", bpm))
    max_bpm = int(tempo_range.get("max", bpm))
    clamped_bpm = max(min_bpm, min(max_bpm, bpm))
    if clamped_bpm != bpm:
        warnings.append(f"bpm clamped from {bpm} to {clamped_bpm}")
    bpm = clamped_bpm

    keyscale = str(selected.get("keyscale", "")).strip()
    if keyscale not in KEYSCALE_CANDIDATES:
        fallback_key = keyscale_for_mode(plan.mode)
        if fallback_key not in KEYSCALE_CANDIDATES:
            fallback_key = KEYSCALE_CANDIDATES[0]
        warnings.append(f"keyscale {keyscale!r} outside allowed list; defaulted to {fallback_key}")
        keyscale = fallback_key

    timesignature = str(selected.get("timesignature") or "4/4").strip() or "4/4"
    vocal_language = str(selected.get("vocal_language") or "Japanese").strip() or "Japanese"
    try:
        selected_duration = float(selected.get("duration_sec", duration_sec))
    except (TypeError, ValueError):
        selected_duration = float(duration_sec)
        warnings.append(f"duration_sec missing/invalid; defaulted to {duration_sec}")
    if abs(selected_duration - float(duration_sec)) > 0.001:
        warnings.append(f"duration_sec normalized from {selected_duration} to requested {duration_sec}")
    selected_duration = float(duration_sec)

    design_intent = selected.get("design_intent")
    if not isinstance(design_intent, dict):
        design_intent = _default_design_intent()
        warnings.append("design_intent missing/invalid; filled default empty fields")
    else:
        defaults = _default_design_intent()
        design_intent = {key: str(design_intent.get(key, defaults[key])).strip() for key in defaults}

    rendered_errors = validate_rendered_ace_inputs(caption, lyrics, lyric_strategy) if caption and lyrics else []
    for error in rendered_errors:
        if error not in errors:
            errors.append(error)

    normalized = {
        "caption": caption,
        "lyrics": lyrics + ("\n" if lyrics and not lyrics.endswith("\n") else ""),
        "bpm": bpm,
        "keyscale": keyscale,
        "timesignature": timesignature,
        "vocal_language": vocal_language,
        "duration_sec": selected_duration,
        "design_intent": design_intent,
        "rationale": str(selected.get("rationale", "")).strip(),
    }
    return {"selected": normalized, "errors": errors, "warnings": warnings, "ok": not errors}


def ace_input_selected_controls(ace_input: dict[str, Any]) -> dict[str, Any]:
    return {
        "bpm": ace_input["bpm"],
        "keyscale": ace_input["keyscale"],
        "timesignature": ace_input["timesignature"],
        "vocal_language": ace_input["vocal_language"],
        "duration_sec": ace_input["duration_sec"],
        "design_intent": ace_input["design_intent"],
    }


def select_ace_input(
    *,
    brief: dict[str, Any],
    plan: MusicPlan,
    conditions: GenerationConditions,
    lyric_strategy: str,
    endpoint: str,
    model: str,
    duration_sec: float = 75.0,
    prev_revision_suggestions: list[dict[str, Any]] | None = None,
    max_retries: int = 2,
) -> tuple[dict[str, Any], dict[str, Any]]:
    client = OpenAI(base_url=endpoint, api_key="EMPTY")
    fewshot_text = get_acestep_fewshot_text(
        brief=brief,
        k=int(os.environ.get("AICOMPOSER_ACE_INPUT_FEWSHOTS", "3")),
    )
    errors: list[str] = []
    attempts: list[dict[str, Any]] = []
    selected: dict[str, Any] | None = None

    for attempt in range(max_retries + 1):
        compact_errors = json.dumps(errors[:3], ensure_ascii=False)
        if len(compact_errors) > 800:
            compact_errors = compact_errors[:800] + "..."
        retry_note = f"\nPrevious validation errors to fix: {compact_errors}" if errors else ""
        revision_note = ""
        if prev_revision_suggestions:
            revision_note = (
                "\nPrevious reviewer suggestions to address:\n"
                + json.dumps(prev_revision_suggestions, ensure_ascii=False, separators=(",", ":"))
            )
        prompt = f"""Write final direct ACE-Step inputs for this original Japanese anime opening.

Return JSON only. Do not choose dictionary IDs. Do not output vocal_profile_id, mix_profile_id,
section_descriptor_ids, section_tag_style, hook_policy, or caption_extra_phrases.

BRIEF:
{json.dumps(compact_brief_for_selector(brief), ensure_ascii=False, separators=(",", ":"))}

PLAN_AND_CONDITIONS:
{json.dumps(selector_payload(plan, conditions), ensure_ascii=False, separators=(",", ":"))}

LYRIC_STRATEGY:
{lyric_strategy} ({lyric_strategy_note(lyric_strategy)})

LOCAL ACE-STEP FEWSHOTS:
{fewshot_text}
{revision_note}

Return schema:
{{"caption":"...","lyrics":"...","bpm":150,"keyscale":"E minor","timesignature":"4/4","vocal_language":"Japanese","duration_sec":75,"design_intent":{{"hook_phrase":"...","emotional_arc":"quiet/determined verse -> rising pre-chorus -> explosive chorus","anime_op_role":"first-season opening for the given story"}},"rationale":"..."}}

Rules:
- Write the final ACE-Step caption directly in English. Include Language: Japanese.
- Caption describes style, mood, vocal, instruments, arrangement, and dynamic arc in prose. Do not put lyric lines in the caption.
- Write final original Japanese lyrics directly with concise ACE section tags.
- Length budget: write a compact 60-90 second OP excerpt ACE can sing completely. Use about 8-12 non-tag lyric lines total, keep each lyric line short, and avoid long multi-clause lines.
- Prefer a short chorus hook that can repeat cleanly over a full verse lyric that may be cut off.
- Use concise tags such as [Intro], [Verse 1], [Pre-Chorus], [Chorus], [Bridge], [Final Chorus], [Outro]. Sparse descriptors like [Chorus - powerful] are allowed.
- Caption and lyrics must be consistent with each other and with the fictional brief.
- Use few-shots as style/format references only; do not copy their lyrics or story content.
- No real anime, songs, artists, studios, labels, companies, or franchises.
- bpm should sit inside plan.tempo_range when possible; code clamps regardless.
- keyscale must be one of: {", ".join(KEYSCALE_CANDIDATES)}.
- timesignature defaults to "4/4"; vocal_language defaults to "Japanese"; duration_sec must use {duration_sec}.
- design_intent is required and short.{retry_note}"""
        start = time.time()
        raw = ""
        llm_error = None
        parsed: dict[str, Any] = {}
        try:
            response = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": "You write direct ACE-Step music generation inputs. Return JSON only."},
                    {"role": "user", "content": prompt},
                ],
                temperature=0.2,
                max_tokens=int(os.environ.get("AICOMPOSER_ACE_INPUT_MAX_TOKENS", "760")),
            )
            raw = response.choices[0].message.content or ""
            parsed = extract_json(raw)
        except Exception as exc:  # pragma: no cover - model-serving edge cases.
            llm_error = repr(exc)
            parsed = {}
        validation = validate_ace_input_selection(
            parsed,
            plan=plan,
            conditions=conditions,
            duration_sec=duration_sec,
            lyric_strategy=lyric_strategy,
        ) if parsed else {"selected": {}, "errors": ["selector returned no parseable JSON"], "warnings": [], "ok": False}
        attempt_errors = list(validation["errors"])
        if llm_error:
            attempt_errors.append(llm_error)
        attempts.append(
            {
                "attempt": attempt,
                "raw_response": raw,
                "parsed": parsed,
                "validation_errors": attempt_errors,
                "validation_warnings": list(validation["warnings"]),
                "elapsed_sec": round(time.time() - start, 3),
            }
        )
        if not attempt_errors:
            selected = dict(validation["selected"])
            break
        errors = attempt_errors

    artifact = {
        "ace_input_selector_raw_response": attempts[-1]["raw_response"] if attempts else "",
        "ace_input_selector_selected_input": selected,
        "ace_input_selector_validation_errors": errors if selected is None else [],
        "ace_input_selector_retry_count": max(0, len(attempts) - 1),
        "ace_input_selector_attempts": attempts,
        "ace_input_fewshot_source": str(FEWSHOT_PATH) if FEWSHOT_PATH.exists() else "inline_fallback",
        "previous_revision_suggestions": prev_revision_suggestions or [],
        "deterministic_creative_fallback_used": False,
    }
    if selected is None:
        raise RuntimeError("ACE_INPUT_SELECTOR_FAILED: " + "; ".join(errors))
    return selected, artifact


def select_ace_controls(
    *,
    brief: dict[str, Any],
    plan: MusicPlan,
    conditions: GenerationConditions,
    lyric_strategy: str,
    endpoint: str,
    model: str,
    max_retries: int = 2,
) -> tuple[dict[str, Any], dict[str, Any]]:
    client = OpenAI(base_url=endpoint, api_key="EMPTY")
    dictionaries = allowed_control_dictionaries()
    errors: list[str] = []
    attempts: list[dict[str, Any]] = []
    selected: dict[str, Any] | None = None

    for attempt in range(max_retries + 1):
        retry_note = f"\nPrevious validation errors: {json.dumps(errors, ensure_ascii=False)}" if errors else ""
        prompt = f"""Choose legal ACE-Step control IDs for this original anime opening.

Return compact JSON only. Do not write final lyrics or a final caption; choose IDs and numeric controls only.

BRIEF:
{json.dumps(compact_brief_for_selector(brief), ensure_ascii=False, separators=(",", ":"))}

PLAN_AND_CONDITIONS:
{json.dumps(selector_payload(plan, conditions), ensure_ascii=False, separators=(",", ":"))}

LYRIC_STRATEGY:
{lyric_strategy} ({lyric_strategy_note(lyric_strategy)})

ALLOWED_CONTROL_DICTIONARIES:
{json.dumps(dictionaries, ensure_ascii=False, separators=(",", ":"))}

Return schema:
{{"vocal_profile_id":"...","mix_profile_id":"...","section_descriptor_ids":["..."],"section_tag_style":"simple|descriptive","hook_policy":"no_forced_repeat|repeat_first_chorus_line|repeat_last_chorus_line|short_hook_only","keyscale":"...","bpm":120,"caption_extra_phrases":["..."]}}

Rules:
- section_descriptor_ids length must equal the number of plan arc segments.
- keyscale must be from keyscale_candidates.
- bpm should be inside the plan tempo_range; code clamps if needed.
- caption_extra_phrases are optional, English only, no Japanese/Chinese characters.
- Do not mention real anime, songs, artists, studios, labels, companies, or franchises.
- Do not output prose outside JSON.{retry_note}"""
        start = time.time()
        raw = ""
        llm_error = None
        try:
            response = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": "You select legal ACE-Step control IDs. Return JSON only."},
                    {"role": "user", "content": prompt},
                ],
                temperature=0,
                max_tokens=360,
            )
            raw = response.choices[0].message.content or ""
            parsed = extract_json(raw)
        except Exception as exc:  # pragma: no cover - model-serving edge cases.
            llm_error = repr(exc)
            parsed = {}

        validation = validate_ace_control_selection(parsed, plan, lyric_strategy) if parsed else None
        attempt_errors = list(validation.errors if validation else ["selector returned no parseable JSON"])
        rendered_caption = ""
        rendered_lyrics = ""
        if validation and validation.ok:
            rendered_caption = render_ace_caption(
                plan=plan,
                conditions=conditions,
                selected_controls=validation.selected_controls,
                lyric_strategy=lyric_strategy,
                verbatim_suffix=VERBATIM_LYRIC_SUFFIX,
            )
            rendered_lyrics = lyrics_from_plan(plan, lyric_style=lyric_strategy, selected_controls=validation.selected_controls)
            attempt_errors.extend(validate_rendered_ace_inputs(rendered_caption, rendered_lyrics, lyric_strategy))
        if llm_error:
            attempt_errors.append(llm_error)
        attempts.append(
            {
                "attempt": attempt,
                "raw_response": raw,
                "parsed": parsed,
                "validation_errors": attempt_errors,
                "validation_warnings": list(validation.warnings if validation else []),
                "elapsed_sec": round(time.time() - start, 3),
            }
        )
        if not attempt_errors and validation:
            selected = validation.selected_controls
            break
        errors = attempt_errors

    artifact = {
        "ace_control_selector_raw_response": attempts[-1]["raw_response"] if attempts else "",
        "ace_control_selector_selected_controls": selected,
        "ace_control_selector_validation_errors": errors if selected is None else [],
        "ace_control_selector_retry_count": max(0, len(attempts) - 1),
        "ace_control_selector_attempts": attempts,
        "allowed_control_dictionaries": dictionaries,
        "deterministic_creative_fallback_used": False,
    }
    if selected is None:
        raise RuntimeError("ACE_CONTROL_SELECTOR_FAILED: " + "; ".join(errors))
    return selected, artifact


def objective_plan_from_music_plan(plan: MusicPlan) -> ObjectivePlan:
    return ObjectivePlan(
        title=plan.title,
        mode=plan.mode,
        tempo_min=float(plan.tempo_range["min"]),
        tempo_max=float(plan.tempo_range["max"]),
        arc=tuple(segment.arousal for segment in plan.arc),
        instrumentation_hints=tuple(plan.instrumentation_hints),
        segment_labels=tuple(segment.label for segment in plan.arc),
        segment_bars=tuple(segment.bars for segment in plan.arc),
        lyrics=tuple(plan.lyrics),
    )


def build_audio_conditions(
    *,
    brief_id: str,
    plan: MusicPlan,
    conditions: GenerationConditions,
    seed: int,
    duration_sec: float,
    batch_size: int,
    model_variant: str = "turbo",
    caption: str | None = None,
    lyrics: str | None = None,
    selected_controls: dict[str, Any] | None = None,
    selector_artifact: dict[str, Any] | None = None,
    lyric_strategy: str = "text",
    thinking: bool = False,
    lm_model_path: str = "",
    use_cot_metas: bool = False,
    use_cot_caption: bool = False,
    use_cot_language: bool = False,
) -> AudioGenerationConditions:
    if model_variant == "sft":
        config_path = "acestep-v15-sft"
        inference_steps = 50
        guidance_scale = 3.5
        batch_size = min(batch_size, 1)
    else:
        config_path = "acestep-v15-turbo"
        inference_steps = 8
        guidance_scale = 1.0
    if selected_controls or caption or lyrics:
        selected_controls = dict(selected_controls or {})
        old_dictionary_fields = {"vocal_profile_id", "mix_profile_id", "section_descriptor_ids", "section_tag_style", "hook_policy"}
        if (caption is None or lyrics is None) and old_dictionary_fields.issubset(selected_controls):
            caption = caption or render_ace_caption(
                plan=plan,
                conditions=conditions,
                selected_controls=selected_controls,
                lyric_strategy=lyric_strategy,
                verbatim_suffix=VERBATIM_LYRIC_SUFFIX,
            )
            lyrics = lyrics or lyrics_from_plan(plan, lyric_style=lyric_strategy, selected_controls=selected_controls)
        bpm = int(selected_controls.get("bpm", conditions.tempo_bpm))
        keyscale = str(selected_controls.get("keyscale", keyscale_for_mode(plan.mode)))
        control_selector_payload = dict(selector_artifact or {})
        control_selector_payload["ace_input_selector_selected_controls"] = selected_controls
        control_selector_payload["ace_input_metadata"] = {
            "bpm": bpm,
            "keyscale": keyscale,
            "timesignature": selected_controls.get("timesignature", "4/4"),
            "vocal_language": selected_controls.get("vocal_language", "Japanese"),
            "duration_sec": selected_controls.get("duration_sec", duration_sec),
            "design_intent": selected_controls.get("design_intent", _default_design_intent()),
        }
        control_selector_payload["deterministic_creative_fallback_used"] = False
    else:
        bpm = conditions.tempo_bpm
        keyscale = keyscale_for_mode(plan.mode)
        control_selector_payload = {
            "deterministic_creative_fallback_used": True,
            "fallback_reason": "no selected ACE controls supplied; debug utility path",
        }
    return AudioGenerationConditions(
        brief_id=brief_id,
        title=plan.title,
        caption=caption or caption_from_plan(plan, conditions, lyric_strategy=lyric_strategy),
        lyrics=lyrics or lyrics_from_plan(plan, lyric_style=lyric_strategy),
        bpm=bpm,
        keyscale=keyscale,
        duration_sec=duration_sec,
        mode=plan.mode,
        target_arc=tuple(segment.arousal for segment in plan.arc),
        segment_labels=tuple(segment.label for segment in plan.arc),
        lyric_strategy=lyric_strategy,
        lyric_strategy_note=lyric_strategy_note(lyric_strategy),
        seed=seed,
        batch_size=batch_size,
        model_variant=model_variant,
        config_path=config_path,
        inference_steps=inference_steps,
        guidance_scale=guidance_scale,
        thinking=thinking,
        lm_model_path=lm_model_path,
        use_cot_metas=use_cot_metas,
        use_cot_caption=use_cot_caption,
        use_cot_language=use_cot_language,
        ace_control_selector=control_selector_payload,
    )


def audio_sanity(path: Path, requested_duration: float) -> dict[str, Any]:
    audio, sr = librosa.load(path, sr=None, mono=False)
    arr = np.asarray(audio)
    if arr.size:
        finite = np.isfinite(arr)
        peak_abs = float(np.nanmax(np.abs(arr)))
        std = float(np.nanstd(arr))
        clipping_ratio = float(np.mean(np.abs(arr) >= 0.999))
        has_nan = bool(np.isnan(arr).any())
        has_inf = bool(np.isinf(arr).any())
    else:
        finite = np.asarray([], dtype=bool)
        peak_abs = 0.0
        std = 0.0
        clipping_ratio = 1.0
        has_nan = False
        has_inf = False
    duration = float(librosa.get_duration(y=arr, sr=sr)) if arr.size else 0.0
    return {
        "path": str(path),
        "sample_rate": int(sr),
        "shape": list(arr.shape),
        "duration_sec": round(duration, 3),
        "requested_duration_sec": requested_duration,
        "std": std,
        "finite_ratio": float(np.mean(finite)) if finite.size else 0.0,
        "has_nan": has_nan,
        "has_inf": has_inf,
        "peak_abs": peak_abs,
        "clipping_ratio": clipping_ratio,
        "constant_like": bool(std < 1e-6),
        "duration_ok": duration >= requested_duration * 0.80,
        "sanity_pass": bool(
            arr.size
            and duration >= requested_duration * 0.80
            and not has_nan
            and not has_inf
            and std >= 1e-6
            and clipping_ratio < 0.001
            and peak_abs <= 1.0
        ),
    }


def score_summary(
    *,
    summary: AudioSummary,
    objective_plan: ObjectivePlan,
    conditions: AudioGenerationConditions,
    role: str,
    out_dir: Path,
    lyric_alignment: bool = False,
    demucs_device: str = "cuda",
    whisper_device: str = "cuda",
    whisper_compute_type: str = "float16",
) -> list[dict[str, Any]]:
    candidates: list[dict[str, Any]] = []
    for idx, wav in enumerate(summary.wav_paths):
        wav_path = Path(wav)
        alignment_report: dict[str, Any] | None = None
        transcript_text: str | None = None
        vocal_target_lines = lyric_lines_from_ace_lyrics(
            conditions.lyrics,
            reference_lines=objective_plan.lyrics,
        )
        scoring_plan = replace(objective_plan, lyrics=vocal_target_lines)
        if lyric_alignment and vocal_target_lines:
            alignment_dir = out_dir / "lyric_alignment" / f"{role}_{idx:02d}"
            alignment_report = run_lyric_alignment(
                wav_path=wav_path,
                target_lines=vocal_target_lines,
                work_dir=alignment_dir,
                demucs_device=demucs_device,
                whisper_device=whisper_device,
                whisper_compute_type=whisper_compute_type,
                fail_soft=True,
            )
            transcript_text = str(alignment_report.get("transcript_text") or "")
            write_json(out_dir / f"{role}_{idx:02d}.lyric_alignment.json", alignment_report)
        result = audio_objective_score(scoring_plan, wav_path, transcript_text=transcript_text)
        sanity = audio_sanity(wav_path, conditions.duration_sec)
        payload = {
            "candidate_id": f"{role}_{idx:02d}",
            "role": role,
            "candidate_index": idx,
            "seed": summary.seeds[idx] if idx < len(summary.seeds) else conditions.seed + idx,
            "wav": str(wav_path),
            "conditions": asdict(conditions),
            "sanity": sanity,
            "objective": result.objective,
            "features": asdict(result.features),
            "decision": result.decision,
            "breakdown": list(result.breakdown),
            "lyric_alignment": alignment_report,
        }
        write_json(out_dir / f"{role}_{idx:02d}.objective.json", payload)
        candidates.append(payload)
    return candidates


def candidate_score(candidate: dict[str, Any]) -> float:
    if not candidate.get("sanity", {}).get("sanity_pass"):
        return -1.0
    if candidate.get("decision", {}).get("desk_reject"):
        return -1.0
    if candidate.get("objective", {}).get("vocal", {}).get("desk_reject"):
        return -1.0
    return float(candidate["objective"]["objective_score"])


def candidate_selection_key(candidate: dict[str, Any]) -> tuple[float, float]:
    vocal = candidate.get("objective", {}).get("vocal", {})
    return (candidate_score(candidate), float(vocal.get("lyric_adherence", 0.0)))


RADAR_AXES = (
    "Arc",
    "Hook",
    "Congruence",
    "Soundness",
    "Prosody",
    "Lyric-Adherence",
)


def radar_values(candidate: dict[str, Any] | None) -> list[float]:
    if not candidate:
        return [0.0] * len(RADAR_AXES)
    obj = candidate.get("objective", {})
    vocal = obj.get("vocal", {})
    return [
        float(obj.get("arc", {}).get("score", 0.0)),
        float(obj.get("hook", {}).get("score", 0.0)),
        float(obj.get("congruence", {}).get("score", 0.0)),
        float(obj.get("soundness", {}).get("score", 0.0)),
        float(vocal.get("prosody", 0.0)),
        float(vocal.get("lyric_adherence", 0.0)),
    ]


def best_role(candidates: list[dict[str, Any]], role: str) -> dict[str, Any] | None:
    role_candidates = [candidate for candidate in candidates if candidate.get("role") == role]
    if not role_candidates:
        return None
    return max(role_candidates, key=candidate_score)


def plot_round_radar(
    *,
    round_dir: Path,
    best_base: dict[str, Any] | None,
    mutation: dict[str, Any] | None,
    elite: dict[str, Any] | None,
    subjective: dict[str, Any] | None = None,
) -> dict[str, str]:
    angles = np.linspace(0, 2 * np.pi, len(RADAR_AXES), endpoint=False).tolist()
    angles += angles[:1]
    fig, ax = plt.subplots(figsize=(7.2, 7.2), subplot_kw={"polar": True})
    ax.set_theta_offset(np.pi / 2)
    ax.set_theta_direction(-1)
    ax.set_ylim(0, 1)
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(RADAR_AXES, fontsize=8)
    ax.set_yticks([0.25, 0.50, 0.75, 1.0])
    ax.set_yticklabels(["0.25", "0.50", "0.75", "1.0"], fontsize=7)

    series = (
        ("best-base", best_base, "#1f77b4"),
        ("mutation", mutation, "#ff7f0e"),
        ("elite", elite, "#2ca02c"),
    )
    for label, candidate, color in series:
        if not candidate:
            continue
        values = radar_values(candidate)
        values += values[:1]
        score = float(candidate.get("objective", {}).get("objective_score", 0.0))
        ax.plot(angles, values, color=color, linewidth=2, label=f"{label} ({score:.3f})")
        ax.fill(angles, values, color=color, alpha=0.10)

    ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.18), ncol=1, fontsize=8)
    ax.set_title("Round Diagnostic Radar", fontsize=12, pad=18)
    if subjective:
        a3 = subjective.get("A3_kikaku_lyric_fit", {})
        if a3:
            flags = subjective.get("flags", [])
            color = "#b00020" if flags else "#333333"
            flag_text = f"; flags={flags}" if flags else ""
            fig.text(
                0.5,
                0.02,
                f"A3 advisory kikaku-lyric fit={a3.get('kikaku_lyric_fit')} verdict={a3.get('verdict')}{flag_text}",
                ha="center",
                va="bottom",
                fontsize=8,
                color=color,
            )
    png = round_dir / "step5.2_review_radar.png"
    svg = round_dir / "step5.2_review_radar.svg"
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(png, dpi=160)
    fig.savefig(svg)
    plt.close(fig)
    return {"png": str(png), "svg": str(svg)}


def plot_loop_curve(run_dir: Path, curve: list[dict[str, Any]], threshold: float = 0.72) -> dict[str, str]:
    rounds = [int(item["round"]) for item in curve]
    selected = [float(item["selected_objective_score"]) for item in curve]
    elite = [float(item["elite_objective_score"]) for item in curve]
    fig, ax = plt.subplots(figsize=(7.8, 4.2))
    ax.plot(rounds, selected, marker="o", label="selected")
    ax.plot(rounds, elite, marker="s", label="elite")
    ax.axhline(threshold, color="#777777", linestyle="--", linewidth=1, label=f"threshold {threshold:.2f}")
    peak_rounds = [int(item["round"]) for item in curve if item.get("selected_chorus_is_peak")]
    if peak_rounds:
        first_peak = min(peak_rounds)
        ax.axvline(first_peak, color="#2ca02c", linestyle=":", linewidth=1.5, label=f"chorus peak from r{first_peak}")
    ax.set_xlabel("round")
    ax.set_ylabel("objective_score")
    ax.set_ylim(0, 1)
    ax.set_title("Loop Objective Curve")
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8)
    png = run_dir / "step6.3_loop_curve.png"
    svg = run_dir / "step6.3_loop_curve.svg"
    fig.tight_layout()
    fig.savefig(png, dpi=160)
    fig.savefig(svg)
    plt.close(fig)
    return {"png": str(png), "svg": str(svg)}


def aggregate_lyric_alignment(candidates: list[dict[str, Any]]) -> dict[str, Any]:
    rows = []
    for candidate in candidates:
        alignment = candidate.get("lyric_alignment") or {}
        rows.append(
            {
                "candidate_id": candidate.get("candidate_id"),
                "role": candidate.get("role"),
                "wav": candidate.get("wav"),
                "ok": alignment.get("ok"),
                "transcript_text": alignment.get("transcript_text", ""),
                "alignment": alignment.get("alignment", {}),
                "work_dir": str(Path(alignment.get("demucs", {}).get("vocal_stem", "")).parent) if alignment.get("demucs") else "",
                "error": alignment.get("error"),
            }
        )
    return {"candidate_count": len(candidates), "candidates": rows}


def write_chain_markdown(
    *,
    run_dir: Path,
    summary: dict[str, Any],
    rounds: list[dict[str, Any]],
    curve_paths: dict[str, str],
) -> None:
    lines = [
        f"# Evidence Chain — {summary['run_id']}",
        "",
        f"- Step 1: `step1_kikaku_brief.json`",
        f"- Step 2: `step2_llm_plan.json`",
        f"- Step 3: `step3_ace_conditions.json`",
        f"- Step 6: final OP `step6.1_final_OP.wav`; name `step6.2_final_name.json`",
        f"- Final elite objective: `{summary['elite_objective_score']}`; arc `{summary['elite_arc_score']}`; chorus peak `{summary['elite_chorus_is_peak']}`",
        "",
        "## Loop Curve",
        "",
        f"![loop curve]({Path(curve_paths['png']).name})",
        "",
        "## Subjective Top 3",
        "",
        f"- Policy: `{summary.get('final_selection_policy', 'objective_elite_preserved')}`",
        f"- Top-3 JSON: `step6.4_subjective_top3.json`",
        f"- Score trends: `step6.5_score_trends.png`",
        "",
        "## Rounds",
        "",
        ]
    for item in rounds:
        round_dir = Path(item["round_dir"])
        rel_round = round_dir.name
        selected = item["selected_candidate"]
        subjective = item.get("subjective", {})
        a3 = subjective.get("A3_kikaku_lyric_fit", {}) if isinstance(subjective, dict) else {}
        a3_line = ""
        if a3:
            a3_line = (
                f"- A3 kikaku-lyric fit: `{a3.get('kikaku_lyric_fit')}` "
                f"verdict `{a3.get('verdict')}` flags `{subjective.get('flags', [])}`"
            )
        lines.extend(
            [
                f"### {rel_round}",
                "",
                f"- Candidates: `{item['candidate_count']}`; valid after desk-reject gate: `{item.get('valid_candidate_count', item['candidate_count'])}`",
                f"- Selected: `{selected['candidate_id']}` objective `{item['selected_objective_score']}` arc `{item['selected_arc_score']}` chorus_peak `{item['selected_chorus_is_peak']}`",
                f"- Advisory: input_fit `{item.get('input_fit_score')}` qwen_listener `{item.get('qwen_listener_score')}` subjective `{item.get('subjective_score')}` reported `{item.get('reported_score')}`",
                f"- Revision-only selection: `{item.get('selected_for_revision_only', False)}`",
                f"- Elite after round: `{item['elite_objective_score']}`",
                f"- Scores: `{rel_round}/step5.1_objective_scores.json`",
                f"- Selection: `{rel_round}/step5.3_selected.json`",
                f"- Lyric alignment: `{rel_round}/step5.4_lyric_alignment.json`",
            ]
        )
        if a3_line:
            lines.append(a3_line)
        lines.extend(
            [
                "",
                f"![{rel_round} radar]({rel_round}/step5.2_review_radar.png)",
                "",
            ]
        )
    (run_dir / "CHAIN.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def audio_a1_text(candidate: dict[str, Any]) -> str:
    obj = candidate["objective"]
    features = candidate["features"]
    return (
        f"A1 audio features: score={obj['objective_score']}, "
        f"arc={obj['arc']['score']} curve={obj['arc']['realized_energy_curve']} "
        f"target={obj['arc']['target_curve']} chorus_peak={obj['arc']['chorus_is_peak']}; "
        f"hook={obj['hook']['score']} repeats={obj['hook']['repeated_sections']}; "
        f"congruence={obj['congruence']['score']} tempo={obj['congruence']['tempo']} "
        f"key={obj['congruence']['key']} {obj['congruence']['mode']}; "
        f"soundness={obj['soundness']['score']} clipping={obj['soundness']['clipping_ratio']} "
        f"silence={obj['soundness']['silence_ratio']}; "
        f"duration={features['duration_sec']}."
    )


def compact_text(value: str, limit: int = 700) -> str:
    text = " ".join(value.split())
    if len(text) <= limit:
        return text
    return text[: limit - 3].rstrip() + "..."


def compact_audio_conditions(conditions: AudioGenerationConditions, *, lyrics_limit: int = 600) -> dict[str, Any]:
    return {
        "caption": compact_text(conditions.caption, 600),
        "lyrics": compact_text(conditions.lyrics, lyrics_limit),
        "bpm": conditions.bpm,
        "keyscale": conditions.keyscale,
        "seed": conditions.seed,
        "batch_size": conditions.batch_size,
        "model_variant": conditions.model_variant,
        "lyric_strategy": conditions.lyric_strategy,
    }


def compact_plan(plan: MusicPlan) -> dict[str, Any]:
    return {
        "title": plan.title,
        "genre_tone": plan.genre_tone,
        "target_emotion": plan.target_emotion,
        "tempo_range": plan.tempo_range,
        "arc": [
            {
                "label": segment.label,
                "valence": segment.valence,
                "arousal": segment.arousal,
                "role": segment.narrative_function,
            }
            for segment in plan.arc
        ],
    }


def compact_subjective(subjective: dict[str, Any]) -> dict[str, Any]:
    judge = subjective.get("judge", {})
    return {
        "route": subjective.get("route"),
        "mood": judge.get("mood_base_match", {}),
        "arc": judge.get("arc_match", {}),
        "hook": judge.get("hook_fit", {}),
        "soundness": judge.get("soundness", {}),
        "suggested_changes": judge.get("suggested_changes", [])[:2] if isinstance(judge.get("suggested_changes"), list) else [],
        "A3_kikaku_lyric_fit": subjective.get("A3_kikaku_lyric_fit", {}),
        "flags": subjective.get("flags", []),
    }


TIER_SCORES = {"low": 0.25, "mid": 0.60, "high": 0.90}


def tier_to_score(value: Any) -> float:
    return TIER_SCORES.get(str(value).strip().lower(), TIER_SCORES["mid"])


def compute_input_fit_score(payload: dict[str, Any]) -> float:
    score = (
        0.26 * tier_to_score(payload.get("story_caption_fit"))
        + 0.26 * tier_to_score(payload.get("story_lyric_fit"))
        + 0.20 * tier_to_score(payload.get("fewshot_style_fit"))
        + 0.18 * tier_to_score(payload.get("design_intent_fit"))
        + 0.10 * tier_to_score(payload.get("metadata_fit"))
    )
    return round(max(0.0, min(1.0, score)), 3)


def compute_listener_score(listener_fit: dict[str, Any]) -> float:
    score = (
        0.22 * tier_to_score(listener_fit.get("hook_impact"))
        + 0.20 * tier_to_score(listener_fit.get("emotional_lift"))
        + 0.18 * tier_to_score(listener_fit.get("anime_op_completion"))
        + 0.14 * tier_to_score(listener_fit.get("vocal_delivery"))
        + 0.12 * tier_to_score(listener_fit.get("arrangement_coherence"))
        + 0.08 * tier_to_score(listener_fit.get("style_match"))
        + 0.06 * tier_to_score(listener_fit.get("replay_value"))
    )
    return round(max(0.0, min(1.0, score)), 3)


def compute_subjective_score(input_fit_score: float, qwen_listener_result: dict[str, Any]) -> dict[str, Any]:
    if qwen_listener_result.get("available"):
        subjective_score = 0.40 * input_fit_score + 0.60 * float(qwen_listener_result["listener_score"])
        confidence = "medium"
    else:
        subjective_score = input_fit_score
        confidence = "low"
    return {
        "input_fit_score": round(float(input_fit_score), 3),
        "qwen_listener_score": qwen_listener_result.get("listener_score"),
        "subjective_score": round(max(0.0, min(1.0, subjective_score)), 3),
        "subjective_confidence": confidence,
        "advisory_only": True,
    }


def ace_input_from_conditions(conditions: AudioGenerationConditions) -> dict[str, Any]:
    metadata = conditions.ace_control_selector.get("ace_input_metadata", {}) if isinstance(conditions.ace_control_selector, dict) else {}
    design_intent = metadata.get("design_intent") if isinstance(metadata, dict) else None
    if not isinstance(design_intent, dict):
        design_intent = _default_design_intent()
    return {
        "caption": conditions.caption,
        "lyrics": conditions.lyrics,
        "bpm": conditions.bpm,
        "keyscale": conditions.keyscale,
        "timesignature": (metadata or {}).get("timesignature", "4/4") if isinstance(metadata, dict) else "4/4",
        "vocal_language": (metadata or {}).get("vocal_language", "Japanese") if isinstance(metadata, dict) else "Japanese",
        "duration_sec": conditions.duration_sec,
        "design_intent": design_intent,
    }


def judge_ace_input_fit(
    *,
    brief: dict[str, Any],
    plan: MusicPlan,
    ace_input: dict[str, Any],
    official_fewshot_text: str,
    endpoint: str,
    model: str,
) -> dict[str, Any]:
    client = OpenAI(base_url=endpoint, api_key="EMPTY")
    prompt = f"""Judge whether this direct ACE-Step input is reasonable before audio generation.
Do not pretend to hear generated audio. Return compact JSON only.

BRIEF:
{json.dumps(compact_brief_for_selector(brief), ensure_ascii=False, separators=(",", ":"))}

PLAN:
{json.dumps(compact_plan(plan), ensure_ascii=False, separators=(",", ":"))}

ACE_INPUT:
{json.dumps({**ace_input, "caption": compact_text(str(ace_input.get("caption", "")), 700), "lyrics": compact_text(str(ace_input.get("lyrics", "")), 700)}, ensure_ascii=False, separators=(",", ":"))}

OFFICIAL_FEWSHOT_STYLE_REFERENCE:
{official_fewshot_text}

Return schema:
{{"story_caption_fit":"low|mid|high","story_lyric_fit":"low|mid|high","fewshot_style_fit":"low|mid|high","design_intent_fit":"low|mid|high","metadata_fit":"low|mid|high","reason":"...","ace_input_revision_suggestion":{{"caption":"...","lyrics":"...","metadata":"...","design_intent":"..."}}}}

Rules:
- Judge text input only, before audio exists.
- fewshot_style_fit explicitly compares caption/lyrics/metadata format against the local few-shot style.
- Do not penalize for missing actual generated hook impact.
- Revision suggestions target direct ACE fields only; never dictionary IDs."""
    start = time.time()
    raw = ""
    llm_error = None
    try:
        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": "You judge direct ACE-Step text inputs only. Return JSON only."},
                {"role": "user", "content": prompt},
            ],
            temperature=0,
            max_tokens=520,
        )
        raw = response.choices[0].message.content or ""
        parsed = extract_json(raw)
    except Exception as exc:  # pragma: no cover - model-serving edge cases.
        llm_error = repr(exc)
        parsed = {}
    if not parsed:
        parsed = {
            "story_caption_fit": "mid",
            "story_lyric_fit": "mid",
            "fewshot_style_fit": "mid",
            "design_intent_fit": "mid",
            "metadata_fit": "mid",
            "reason": "input_fit judge unavailable; neutral advisory score used.",
            "ace_input_revision_suggestion": {"caption": "", "lyrics": "", "metadata": "", "design_intent": ""},
        }
    for key in ("story_caption_fit", "story_lyric_fit", "fewshot_style_fit", "design_intent_fit", "metadata_fit"):
        tier = str(parsed.get(key, "mid")).strip().lower()
        parsed[key] = tier if tier in TIER_SCORES else "mid"
    suggestion = parsed.get("ace_input_revision_suggestion")
    if not isinstance(suggestion, dict):
        suggestion = {"caption": "", "lyrics": "", "metadata": "", "design_intent": ""}
    parsed["ace_input_revision_suggestion"] = {
        "caption": str(suggestion.get("caption", "")),
        "lyrics": str(suggestion.get("lyrics", "")),
        "metadata": str(suggestion.get("metadata", "")),
        "design_intent": str(suggestion.get("design_intent", "")),
    }
    parsed["input_fit_score"] = compute_input_fit_score(parsed)
    parsed["raw_response"] = raw
    if llm_error:
        parsed["llm_error"] = llm_error
    parsed["elapsed_sec"] = round(time.time() - start, 3)
    parsed["advisory_only"] = True
    return parsed


def judge_listener_from_description(
    *,
    description: str,
    brief: dict[str, Any],
    plan: MusicPlan,
    ace_input: dict[str, Any],
    design_intent: dict[str, Any],
    objective_summary: str,
    endpoint: str,
    model: str,
) -> dict[str, Any]:
    client = OpenAI(base_url=endpoint, api_key="EMPTY")
    prompt = f"""Judge a Qwen2-Audio free-text description of a generated anime OP candidate.
Return compact JSON only. The audio description is the only listening evidence.

BRIEF:
{json.dumps(compact_brief_for_selector(brief), ensure_ascii=False, separators=(",", ":"))}

PLAN:
{json.dumps(compact_plan(plan), ensure_ascii=False, separators=(",", ":"))}

ACE_INPUT:
{json.dumps({**ace_input, "caption": compact_text(str(ace_input.get("caption", "")), 550), "lyrics": compact_text(str(ace_input.get("lyrics", "")), 550)}, ensure_ascii=False, separators=(",", ":"))}

DESIGN_INTENT:
{json.dumps(design_intent, ensure_ascii=False, separators=(",", ":"))}

OBJECTIVE_SUMMARY:
{objective_summary}

QWEN2_AUDIO_DESCRIPTION:
{description}

Return schema:
{{"audio_summary":{{"detected_style":"","detected_vocal":"","detected_structure":"","main_strength":"","main_weakness":""}},"listener_fit":{{"hook_impact":"low|mid|high","emotional_lift":"low|mid|high","anime_op_completion":"low|mid|high","vocal_delivery":"low|mid|high","arrangement_coherence":"low|mid|high","style_match":"low|mid|high","replay_value":"low|mid|high"}},"revision_hint":{{"priority":"hook|emotion|vocal|arrangement|style|none","suggestion":""}}}}

Do not output listener_score; code computes it from tiers."""
    start = time.time()
    raw = ""
    llm_error = None
    try:
        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": "You judge a text audio description for advisory music fit. Return JSON only."},
                {"role": "user", "content": prompt},
            ],
            temperature=0,
            max_tokens=520,
        )
        raw = response.choices[0].message.content or ""
        parsed = extract_json(raw)
    except Exception as exc:  # pragma: no cover - model-serving edge cases.
        llm_error = repr(exc)
        parsed = {}
    if not parsed:
        parsed = {
            "audio_summary": {
                "detected_style": "",
                "detected_vocal": "",
                "detected_structure": "",
                "main_strength": "",
                "main_weakness": "listener judge unavailable",
            },
            "listener_fit": {
                "hook_impact": "mid",
                "emotional_lift": "mid",
                "anime_op_completion": "mid",
                "vocal_delivery": "mid",
                "arrangement_coherence": "mid",
                "style_match": "mid",
                "replay_value": "mid",
            },
            "revision_hint": {"priority": "none", "suggestion": ""},
        }
    listener_fit = parsed.get("listener_fit")
    if not isinstance(listener_fit, dict):
        listener_fit = {}
    normalized_fit = {}
    for key in ("hook_impact", "emotional_lift", "anime_op_completion", "vocal_delivery", "arrangement_coherence", "style_match", "replay_value"):
        tier = str(listener_fit.get(key, "mid")).strip().lower()
        normalized_fit[key] = tier if tier in TIER_SCORES else "mid"
    parsed["listener_fit"] = normalized_fit
    parsed["listener_score"] = compute_listener_score(normalized_fit)
    parsed["raw_judge_response"] = raw
    if llm_error:
        parsed["llm_error"] = llm_error
    parsed["elapsed_sec"] = round(time.time() - start, 3)
    return parsed


def run_qwen_audio_listener(
    *,
    audio_path: Path,
    brief: dict[str, Any],
    plan: MusicPlan,
    ace_input: dict[str, Any],
    objective_summary: str,
    endpoint: str | None = None,
    model: str | None = None,
    musicqa_gpu: str | None = None,
) -> dict[str, Any]:
    if not endpoint or not model:
        return {"available": False, "listener_score": None, "reason": "qwen listener disabled", "advisory_only": True}
    try:
        description = describe_audio_with_qwen2_audio(audio_path, musicqa_gpu=musicqa_gpu)
    except Exception as exc:  # pragma: no cover - optional model availability.
        return {"available": False, "listener_score": None, "reason": repr(exc), "advisory_only": True}
    design_intent = ace_input.get("design_intent") if isinstance(ace_input.get("design_intent"), dict) else _default_design_intent()
    judged = judge_listener_from_description(
        description=description.text,
        brief=brief,
        plan=plan,
        ace_input=ace_input,
        design_intent=design_intent,
        objective_summary=objective_summary,
        endpoint=endpoint,
        model=model,
    )
    return {
        "available": True,
        "audio_description": asdict(description),
        "audio_summary": judged.get("audio_summary", {}),
        "listener_fit": judged.get("listener_fit", {}),
        "listener_score": judged.get("listener_score"),
        "revision_hint": judged.get("revision_hint", {"priority": "none", "suggestion": ""}),
        "raw_judge_response": judged.get("raw_judge_response", ""),
        "elapsed_sec": judged.get("elapsed_sec"),
        "advisory_only": True,
    }


def collect_direct_revision_suggestions(
    *,
    selected: dict[str, Any],
    input_fit: dict[str, Any],
    listener: dict[str, Any],
) -> list[dict[str, Any]]:
    suggestions: list[dict[str, Any]] = [
        {"source": "objective_diagnostics", "objective_failure_hints": objective_revision_hints(selected)}
    ]
    input_suggestion = input_fit.get("ace_input_revision_suggestion")
    if isinstance(input_suggestion, dict) and any(str(value).strip() for value in input_suggestion.values()):
        suggestions.append({"source": "input_fit", **input_suggestion})
    listener_hint = listener.get("revision_hint")
    if isinstance(listener_hint, dict) and str(listener_hint.get("suggestion", "")).strip():
        suggestions.append({"source": "qwen_listener", **listener_hint})
    return suggestions[:4]


AUDIO_JUDGE_SYSTEM = """You are the advisory anime OP music director for AI Composer.
The deterministic audio objective reviewer is the hard gate; do not replace or alter its score.
Read the objective features and, when present, the audio-listening description. Suggest concrete ACE-Step input edits only."""


def judge_audio_fit(
    *,
    plan: MusicPlan,
    conditions: AudioGenerationConditions,
    candidate: dict[str, Any],
    endpoint: str,
    model: str,
    a2_text: str | None,
) -> dict[str, Any]:
    client = OpenAI(base_url=endpoint, api_key="EMPTY")
    plan_json = {
        "title": plan.title,
        "genre_tone": plan.genre_tone,
        "target_emotion": plan.target_emotion,
        "mode": plan.mode,
        "tempo_range": plan.tempo_range,
        "arc": [asdict(segment) for segment in plan.arc],
        "instrumentation_hints": plan.instrumentation_hints,
    }
    controls = {
        "caption": conditions.caption,
        "lyrics": conditions.lyrics,
        "bpm": conditions.bpm,
        "keyscale": conditions.keyscale,
        "seed": conditions.seed,
        "model_variant": conditions.model_variant,
        "lyric_strategy": conditions.lyric_strategy,
    }
    prompt = f"""Review this ACE-Step candidate. Return compact JSON only.

PLAN JSON:
{json.dumps(plan_json, ensure_ascii=False, separators=(",", ":"))}

ACE INPUTS:
{json.dumps({**controls, "caption": compact_text(conditions.caption, 500), "lyrics": compact_text(conditions.lyrics, 500)}, ensure_ascii=False, separators=(",", ":"))}

OBJECTIVE/A1:
{audio_a1_text(candidate)}

A2 LISTENING:
{a2_text or "Not available; judge with A1 only."}

Return schema:
{{"route":"a1|a1+a2","judge":{{"mood_base_match":{{"verdict":"match|partial|mismatch","reason":"..."}},"arc_match":{{"verdict":"match|partial|mismatch","reason":"..."}},"hook_fit":{{"verdict":"match|partial|mismatch","reason":"..."}},"soundness":{{"verdict":"clean|minor_issue|major_issue","reason":"..."}},"suggested_changes":["CONTROL_JSON: {{...}}"],"major_issue":false}}}}

Allowed CONTROL_JSON controls:
- caption_append: {{"control":"caption_append","text":"...","reason":"..."}}
- lyrics_replace: {{"control":"lyrics_replace","lyrics":"...","reason":"..."}}
- bpm_set: {{"control":"bpm_set","bpm":120,"reason":"..."}}
- key_set: {{"control":"key_set","keyscale":"F# minor","reason":"..."}}
- seed_delta: {{"control":"seed_delta","delta":97,"reason":"..."}}
- model_variant_set: {{"control":"model_variant_set","model_variant":"turbo|sft","reason":"..."}}
If suggesting lyrics_replace, keep it compact enough for ACE-Step to sing completely in 60-90 seconds:
about 8-12 non-tag lyric lines total, short one-phrase lines, concise hook.
Keep suggested_changes <=2. Do not output an objective score."""
    start = time.time()
    raw = ""
    llm_error = None
    try:
        response = client.chat.completions.create(
            model=model,
            messages=[{"role": "system", "content": AUDIO_JUDGE_SYSTEM}, {"role": "user", "content": prompt}],
            temperature=0,
            max_tokens=300,
        )
        raw = response.choices[0].message.content or ""
    except Exception as exc:  # pragma: no cover - cluster serving edge cases.
        llm_error = repr(exc)
    elapsed = time.time() - start
    try:
        parsed = extract_json(raw) if raw else {}
    except ValueError:
        parsed = {}
    if not parsed:
        parsed = {
            "route": "a1+a2" if a2_text else "a1",
            "judge": {
                "mood_base_match": {"verdict": "partial", "reason": "judge unavailable; objective features only"},
                "arc_match": {"verdict": "partial", "reason": "judge unavailable; objective features only"},
                "hook_fit": {"verdict": "partial", "reason": "judge unavailable; objective features only"},
                "soundness": {"verdict": "minor_issue", "reason": "judge unavailable; objective features only"},
                "suggested_changes": [],
                "major_issue": False,
            },
        }
    parsed["raw_judge_text"] = raw
    if llm_error:
        parsed["llm_error"] = llm_error
    parsed["elapsed_sec"] = round(elapsed, 3)
    parsed["advisory_only"] = True
    parsed["objective_feature_text"] = audio_a1_text(candidate)
    if a2_text:
        parsed["A2_listen_desc"] = a2_text
    return parsed


A3_SYSTEM = """You are the advisory story-lyric semantic fit reviewer for AI Composer.
This is NOT the deterministic objective gate. Judge only whether the Japanese lyrics are faithful to the fictional kikaku brief, and suggest input-only lyric repair if needed."""


def compact_kikaku_brief(brief: dict[str, Any]) -> dict[str, Any]:
    if brief.get("schema") == "kikaku_v1":
        return {
            "slug": brief.get("slug"),
            "title_jp": brief.get("title_jp"),
            "genre": brief.get("genre"),
            "logline_jp": brief.get("logline_jp"),
            "sekkai_jp": compact_text(str(brief.get("sekkai_jp", "")), 500),
            "arasuji_jp": compact_text(str(brief.get("arasuji_jp", "")), 800),
            "themes_jp": brief.get("themes_jp", []),
            "key_scenes_jp": brief.get("key_scenes_jp", []),
        }
    return {
        "id": brief.get("id"),
        "title": brief.get("title"),
        "prompt": compact_text(str(brief.get("prompt", brief)), 900),
    }


def judge_kikaku_lyric_fit(
    *,
    brief: dict[str, Any],
    conditions: AudioGenerationConditions,
    endpoint: str,
    model: str,
) -> dict[str, Any]:
    client = OpenAI(base_url=endpoint, api_key="EMPTY")
    kana_rule = (
        "If you propose lyrics_replace, preserve structure tags and write lyric lines in hiragana/kana only, no kanji."
        if conditions.lyric_strategy.startswith("kana")
        else "If you propose lyrics_replace, preserve structure tags and write natural Japanese lyrics."
    )
    prompt = f"""Judge whether these ACE input lyrics semantically fit the fictional anime kikaku.

KIKAKU:
{json.dumps(compact_kikaku_brief(brief), ensure_ascii=False, separators=(",", ":"))}

ACE LYRICS:
{conditions.lyrics}

Return compact JSON only:
{{"kikaku_lyric_fit":0.0,"verdict":"match|partial|mismatch","reason":"...","imagery_to_use":["..."],"suggested_change":{{"control":"lyrics_replace","lyrics":"...","reason":"..."}}}}

Use kikaku_lyric_fit 0.0-1.0. A mismatch means the lyrics clearly use the wrong story, emotional premise, or genre.
A partial means generic but not wrong. If you propose lyrics_replace, write fresh compact OP lyrics inspired by the brief's
emotional premise; use about 8-12 non-tag lyric lines total so ACE-Step can sing them completely in 60-90 seconds.
Keep each lyric line short, avoid long multi-clause lines, and do not copy distinctive brief phrases, list setting nouns,
or simply add proper names. {kana_rule}
This is advisory only and must not alter objective_score."""
    start = time.time()
    raw = ""
    llm_error = None
    try:
        response = client.chat.completions.create(
            model=model,
            messages=[{"role": "system", "content": A3_SYSTEM}, {"role": "user", "content": prompt}],
            temperature=0,
            max_tokens=420,
        )
        raw = response.choices[0].message.content or ""
    except Exception as exc:  # pragma: no cover - cluster serving edge cases.
        llm_error = repr(exc)
    elapsed = time.time() - start
    try:
        parsed = extract_json(raw) if raw else {}
    except ValueError:
        parsed = {}
    if not parsed:
        parsed = {
            "kikaku_lyric_fit": 0.5,
            "verdict": "partial",
            "reason": "A3 unavailable; no semantic mismatch asserted.",
            "imagery_to_use": [],
            "suggested_change": {},
        }
    try:
        fit = float(parsed.get("kikaku_lyric_fit", 0.5))
    except (TypeError, ValueError):
        fit = 0.5
    parsed["kikaku_lyric_fit"] = round(max(0.0, min(1.0, fit)), 3)
    verdict = str(parsed.get("verdict", "partial")).lower()
    if verdict not in {"match", "partial", "mismatch"}:
        verdict = "partial"
    parsed["verdict"] = verdict
    suggested = parsed.get("suggested_change")
    if isinstance(suggested, dict) and suggested.get("control") == "lyrics_replace":
        lyrics = str(suggested.get("lyrics", ""))
        if conditions.lyric_strategy.startswith("kana") and has_kanji(lyrics):
            parsed["suggested_change_skipped_reason"] = "A3 returned kanji under kana ACE lyric strategy."
            parsed["suggested_change"] = {}
    else:
        parsed["suggested_change"] = {}
    parsed["raw_response"] = raw
    if llm_error:
        parsed["llm_error"] = llm_error
    parsed["elapsed_sec"] = round(elapsed, 3)
    parsed["advisory_only"] = True
    return parsed


def attach_a3_to_subjective(subjective: dict[str, Any], a3: dict[str, Any]) -> dict[str, Any]:
    payload = dict(subjective)
    payload["A3_kikaku_lyric_fit"] = a3
    flags = list(payload.get("flags", [])) if isinstance(payload.get("flags", []), list) else []
    is_mismatch = a3.get("verdict") == "mismatch" or float(a3.get("kikaku_lyric_fit", 0.5)) < 0.45
    if is_mismatch and "KIKAKU_LYRIC_MISMATCH" not in flags:
        flags.append("KIKAKU_LYRIC_MISMATCH")
    payload["flags"] = flags
    suggested = a3.get("suggested_change")
    if is_mismatch and isinstance(suggested, dict) and suggested.get("control") == "lyrics_replace":
        judge = dict(payload.get("judge", {}))
        changes = judge.get("suggested_changes", [])
        if not isinstance(changes, list):
            changes = []
        changes = [
            {
                **suggested,
                "reason": str(suggested.get("reason", "A3 kikaku-lyric mismatch repair")),
                "source": "A3_kikaku_lyric_fit",
            },
            *changes,
        ][:2]
        judge["suggested_changes"] = changes
        payload["judge"] = judge
    return payload


def parse_control_json(subjective: dict[str, Any]) -> list[dict[str, Any]]:
    controls: list[dict[str, Any]] = []
    for item in subjective.get("judge", {}).get("suggested_changes", []):
        if isinstance(item, dict):
            controls.append(item)
            continue
        if not isinstance(item, str) or "CONTROL_JSON:" not in item:
            continue
        text = item.split("CONTROL_JSON:", 1)[1].strip()
        match = re.search(r"\{.*\}", text)
        if not match:
            continue
        try:
            controls.append(json.loads(match.group(0)))
        except json.JSONDecodeError:
            continue
    return controls[:2]


def guard_minimum_lyric_density(
    conditions: AudioGenerationConditions,
    plan: MusicPlan,
) -> tuple[AudioGenerationConditions, dict[str, Any] | None]:
    normalized = normalize_section_tag_lines(conditions.lyrics)
    lines = lyric_lines_from_ace_lyrics(normalized, reference_lines=plan.lyrics)
    min_lines = 3 if len(plan.lyrics) >= 3 else len(plan.lyrics)
    if len(lines) >= min_lines:
        if normalized != conditions.lyrics:
            old = conditions.lyrics
            conditions = replace(conditions, lyrics=normalized)
            return conditions, {
                "control": "lyrics_normalize",
                "old": old,
                "new": normalized,
                "reason": "split inline structure tags without changing lyric text",
            }
        return conditions, None

    repaired = lyrics_from_plan(plan, lyric_style=conditions.lyric_strategy)
    old = conditions.lyrics
    conditions = replace(conditions, lyrics=repaired)
    return conditions, {
        "control": "lyrics_guard",
        "old": old,
        "new": repaired,
        "reason": f"prevented sparse ACE lyrics ({len(lines)} lines < {min_lines}); restored LLM plan lyrics",
    }


def apply_revision_controls(
    *,
    previous: AudioGenerationConditions,
    brief: dict[str, Any] | None,
    plan: MusicPlan,
    selected: dict[str, Any],
    subjective: dict[str, Any],
    raw_revision: dict[str, Any] | None,
    next_seed: int,
) -> tuple[AudioGenerationConditions, list[dict[str, Any]]]:
    next_conditions = replace(previous, seed=next_seed)
    changes: list[dict[str, Any]] = [
        {"control": "seed", "old": previous.seed, "new": next_seed, "reason": "re-gacha next round"}
    ]
    controls = parse_control_json(subjective)
    if raw_revision:
        controls.extend(raw_revision.get("changed_controls", []) if isinstance(raw_revision.get("changed_controls"), list) else [])
    for control in controls[:4]:
        kind = str(control.get("control", ""))
        if kind == "caption_append":
            text = str(control.get("text", "")).strip()
            if contains_cjk(text) or has_forbidden_reference(text):
                changes.append(
                    {
                        "control": "caption",
                        "old": next_conditions.caption,
                        "new": text,
                        "reason": "skipped invalid caption_append; ACE caption must stay English and avoid real references",
                        "skipped": True,
                    }
                )
                continue
            if text and text not in next_conditions.caption:
                old = next_conditions.caption
                next_conditions = replace(next_conditions, caption=f"{old} {text}")
                changes.append({"control": "caption", "old": old, "new": next_conditions.caption, "reason": control.get("reason", "")})
        elif kind == "lyrics_replace":
            lyrics = normalize_section_tag_lines(str(control.get("lyrics", "")))
            if lyrics:
                if next_conditions.lyric_strategy.startswith("kana") and has_kanji(lyrics):
                    changes.append(
                        {
                            "control": "lyrics",
                            "old": next_conditions.lyrics,
                            "new": lyrics + "\n",
                            "reason": "skipped kanji lyric replacement under kana ACE lyric strategy",
                            "skipped": True,
                        }
                    )
                    continue
                if (
                    not next_conditions.lyric_strategy.startswith("kana")
                    and lyrics_are_kana_only(lyrics)
                ):
                    changes.append(
                        {
                            "control": "lyrics",
                            "old": next_conditions.lyrics,
                            "new": lyrics,
                            "reason": "skipped kana-only lyric replacement under text_verbatim strategy",
                            "skipped": True,
                        }
                    )
                    continue
                literal_hits = literal_lyric_term_hits(lyrics, brief)
                if literal_hits:
                    changes.append(
                        {
                            "control": "lyrics",
                            "old": next_conditions.lyrics,
                            "new": lyrics,
                            "reason": "skipped high-freedom lyric replacement with literal brief/title/proper terms",
                            "skipped": True,
                            "literal_term_hits": literal_hits,
                        }
                    )
                    continue
                old = next_conditions.lyrics
                next_conditions = replace(next_conditions, lyrics=lyrics)
                changes.append({"control": "lyrics", "old": old, "new": next_conditions.lyrics, "reason": control.get("reason", "")})
        elif kind == "bpm_set":
            try:
                bpm = int(control.get("bpm"))
            except (TypeError, ValueError):
                continue
            bpm = max(plan.tempo_range["min"], min(plan.tempo_range["max"], bpm))
            if bpm != next_conditions.bpm:
                old = next_conditions.bpm
                next_conditions = replace(next_conditions, bpm=bpm)
                changes.append({"control": "bpm", "old": old, "new": bpm, "reason": control.get("reason", "")})
        elif kind == "key_set":
            keyscale = str(control.get("keyscale", "")).strip()
            if keyscale and keyscale in KEYSCALE_CANDIDATES:
                old = next_conditions.keyscale
                next_conditions = replace(next_conditions, keyscale=keyscale)
                changes.append({"control": "key", "old": old, "new": keyscale, "reason": control.get("reason", "")})
            elif keyscale:
                changes.append(
                    {
                        "control": "key",
                        "old": next_conditions.keyscale,
                        "new": keyscale,
                        "reason": "skipped key_set outside allowed keyscale list",
                        "skipped": True,
                    }
                )
        elif kind == "seed_delta":
            try:
                delta = int(control.get("delta", 0))
            except (TypeError, ValueError):
                delta = 0
            if delta:
                old = next_conditions.seed
                next_conditions = replace(next_conditions, seed=old + delta)
                changes.append({"control": "seed", "old": old, "new": next_conditions.seed, "reason": control.get("reason", "")})
        elif kind == "model_variant_set":
            variant = str(control.get("model_variant", "")).strip()
            if variant in MODEL_VARIANTS and variant != next_conditions.model_variant:
                old = next_conditions.model_variant
                batch_size = 1 if variant == "sft" else previous.batch_size
                next_conditions = replace(
                    next_conditions,
                    model_variant=variant,
                    config_path="acestep-v15-sft" if variant == "sft" else "acestep-v15-turbo",
                    inference_steps=50 if variant == "sft" else 8,
                    guidance_scale=3.5 if variant == "sft" else 1.0,
                    batch_size=batch_size,
                )
                changes.append({"control": "model_variant", "old": old, "new": variant, "reason": control.get("reason", "")})
            elif variant:
                changes.append(
                    {
                        "control": "model_variant",
                        "old": next_conditions.model_variant,
                        "new": variant,
                        "reason": "skipped model_variant_set outside allowed model variants",
                        "skipped": True,
                    }
                )
        elif kind:
            changes.append({"control": kind, "reason": "skipped unknown changed_control", "skipped": True})
    next_conditions, lyric_guard_change = guard_minimum_lyric_density(next_conditions, plan)
    if lyric_guard_change:
        changes.append(lyric_guard_change)
    return next_conditions, changes


def objective_revision_hints(selected: dict[str, Any]) -> dict[str, Any]:
    objective = selected.get("objective", {})
    arc = objective.get("arc", {})
    hook = objective.get("hook", {})
    congruence = objective.get("congruence", {})
    hints: dict[str, Any] = {
        "arc_needs_attention": bool(not arc.get("chorus_is_peak") or float(arc.get("score", 0.0)) < 0.70),
        "hook_needs_attention": bool(float(hook.get("score", 0.0)) < 0.70),
        "tempo_needs_attention": bool(float(congruence.get("tempo_score", 1.0)) < 0.80),
        "top_fix": selected.get("decision", {}).get("top_fix", {}),
    }
    return hints


def revise_audio_conditions(
    *,
    previous: AudioGenerationConditions,
    brief: dict[str, Any] | None,
    plan: MusicPlan,
    selected: dict[str, Any],
    subjective: dict[str, Any],
    endpoint: str,
    model: str,
    next_seed: int,
) -> tuple[AudioGenerationConditions, dict[str, Any]]:
    client = OpenAI(base_url=endpoint, api_key="EMPTY")
    selected_compact = {
        "a1": audio_a1_text(selected),
        "objective_failure_hints": objective_revision_hints(selected),
    }
    prompt = f"""Revise only ACE-Step input controls for the next round.

Fixed plan:
{json.dumps(compact_plan(plan), ensure_ascii=False, separators=(",", ":"))}

Previous ACE conditions:
{json.dumps(compact_audio_conditions(previous), ensure_ascii=False, separators=(",", ":"))}

Selected objective:
{json.dumps(selected_compact, ensure_ascii=False, separators=(",", ":"))}

Subjective advisory:
{json.dumps(compact_subjective(subjective), ensure_ascii=False, separators=(",", ":"))}

Return compact JSON only:
{{"revision_reason":"...","changed_controls":[{{"control":"caption_append|lyrics_replace|bpm_set|key_set|seed_delta|model_variant_set","text":"","lyrics":"","bpm":0,"keyscale":"","delta":0,"model_variant":"turbo|sft","reason":"..."}}]}}

Current ACE lyric strategy: {previous.lyric_strategy} ({lyric_strategy_note(previous.lyric_strategy)}).
Use at most 2 changed_controls. Treat objective_failure_hints as advisory input for your chosen controls.
Prefer caption_append/seed_delta unless lyrics are the problem.
caption_append text must be English only, with no Japanese/Chinese characters.
key_set keyscale must be one of: {", ".join(KEYSCALE_CANDIDATES)}.
If you use lyrics_replace under a kana strategy, keep structure tags and write lyric lines in hiragana/kana only, with no kanji.
If you use lyrics_replace under a text_verbatim strategy, use normal Japanese surface writing with kanji where natural; do not return phonetic kana-only readings.
If you use lyrics_replace, write high-freedom original OP lyrics inspired by the fixed plan, but keep them short enough
for ACE-Step to sing completely in 60-90 seconds: about 8-12 non-tag lyric lines total, short one-phrase lyric lines,
and a concise chorus hook. Do not summarize the plot, copy distinctive plan/brief phrases, or merely append story
nouns/proper names to game the story fit.
Do not use literal title terms, character names, or quoted concept names; such lyric replacements are discarded by a deterministic input guard.
Do not train or alter weights. Do not change the story. Inputs only."""
    start = time.time()
    raw = ""
    llm_error = None
    try:
        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": "You revise ACE-Step inputs for an original anime OP. Return JSON only."},
                {"role": "user", "content": prompt},
            ],
            temperature=0,
            max_tokens=220,
        )
        raw = response.choices[0].message.content or ""
    except Exception as exc:  # pragma: no cover - cluster serving edge cases.
        llm_error = repr(exc)
    elapsed = time.time() - start
    try:
        parsed = extract_json(raw) if raw else {}
    except ValueError:
        parsed = {}
    if not parsed:
        parsed = {"revision_reason": "revision unavailable; no creative fallback controls applied", "changed_controls": []}
    next_conditions, changes = apply_revision_controls(
        previous=previous,
        brief=brief,
        plan=plan,
        selected=selected,
        subjective=subjective,
        raw_revision=parsed,
        next_seed=next_seed,
    )
    artifact = {
        "raw_response": raw,
        "parsed": parsed,
        "llm_error": llm_error,
        "elapsed_sec": round(elapsed, 3),
        "changed_controls": changes,
        "next_conditions": asdict(next_conditions),
    }
    return next_conditions, artifact


def validate_mutation_payload(
    parsed: dict[str, Any],
    *,
    base: AudioGenerationConditions,
    plan: MusicPlan,
    brief: dict[str, Any],
) -> tuple[dict[str, Any], list[str]]:
    errors: list[str] = []
    caption = str(parsed.get("caption", "")).strip()
    if not caption:
        errors.append("caption is required")
    if contains_cjk(caption):
        errors.append("caption must be English/CJK-free")
    if "Language: Japanese" not in caption:
        errors.append('caption must include "Language: Japanese"')
    if has_forbidden_reference(caption):
        errors.append("caption contains a real anime/song/company reference")

    lyrics = normalize_section_tag_lines(str(parsed.get("lyrics", "")).strip())
    if not lyrics:
        errors.append("lyrics are required")
    errors.extend(validate_structure_tags(lyrics))
    if base.lyric_strategy.startswith("kana") and has_kanji(lyrics):
        errors.append("lyrics contain kanji under kana ACE lyric strategy")
    if not base.lyric_strategy.startswith("kana") and lyrics_are_kana_only(lyrics):
        errors.append("lyrics are kana-only under text_verbatim lyric strategy")
    if not lyric_lines_from_ace_lyrics(lyrics):
        errors.append("lyrics must contain at least one non-tag lyric line")
    literal_hits = literal_lyric_term_hits(lyrics, brief)
    if literal_hits:
        errors.append(f"lyrics contain literal brief/title/proper terms: {literal_hits}")
    if has_forbidden_reference(lyrics):
        errors.append("lyrics contain a real anime/song/company reference")

    try:
        bpm = int(parsed.get("bpm"))
    except (TypeError, ValueError):
        errors.append("bpm must be an integer")
        bpm = base.bpm
    bpm = max(plan.tempo_range["min"], min(plan.tempo_range["max"], bpm))

    keyscale = str(parsed.get("keyscale", "")).strip()
    if keyscale not in KEYSCALE_CANDIDATES:
        errors.append(f"keyscale must be one of {list(KEYSCALE_CANDIDATES)}")

    return {
        "caption": caption,
        "lyrics": lyrics,
        "bpm": bpm,
        "keyscale": keyscale,
        "insight": str(parsed.get("insight", "")).strip(),
    }, errors


def mutation_conditions(
    *,
    brief: dict[str, Any],
    plan: MusicPlan,
    base: AudioGenerationConditions,
    endpoint: str,
    model: str,
    seed: int,
) -> tuple[AudioGenerationConditions | None, dict[str, Any]]:
    client = OpenAI(base_url=endpoint, api_key="EMPTY")
    if brief.get("schema") == "kikaku_v1":
        brief_for_prompt = {
            "slug": brief.get("slug"),
            "title_jp": brief.get("title_jp"),
            "title_reading": brief.get("title_reading"),
            "genre": brief.get("genre"),
            "logline_jp": brief.get("logline_jp"),
            "arasuji_jp": compact_text(str(brief.get("arasuji_jp", "")), 700),
            "themes_jp": brief.get("themes_jp", []),
            "key_scenes_jp": brief.get("key_scenes_jp", []),
        }
    else:
        brief_for_prompt = {"id": brief.get("id"), "title": brief.get("title"), "prompt": compact_text(str(brief.get("prompt", brief)), 700)}
    base_prompt = f"""Create one bold inspiration-mutation ACE-Step condition set.

It must stay faithful to this fictional brief and original Japanese OP task, but reinterpret the style/lyrics more boldly than incremental revision. It still competes under the same deterministic objective reviewer.

BRIEF:
{json.dumps(brief_for_prompt, ensure_ascii=False, separators=(",", ":"))}

PLAN:
{json.dumps(compact_plan(plan), ensure_ascii=False, separators=(",", ":"))}

BASE ACE CONDITIONS:
{json.dumps(compact_audio_conditions(base, lyrics_limit=500), ensure_ascii=False, separators=(",", ":"))}

Return compact JSON only:
{{"insight":"...","caption":"...","lyrics":"...","bpm":0,"keyscale":"..."}}

Caption must be English and include Language: Japanese.
Current ACE lyric strategy: {base.lyric_strategy} ({lyric_strategy_note(base.lyric_strategy)}).
Lyrics must be Japanese with structure tags. Under a kana strategy, lyric lines must be hiragana/kana only, no kanji. Under a text_verbatim strategy, use normal Japanese surface writing with kanji where natural; do not return phonetic kana-only readings.
High-freedom lyric rule: if you change lyrics, write a fresh anime-OP lyric inspired by the brief's emotional premise.
Length budget: keep mutation lyrics short enough for ACE-Step to sing completely in 60-90 seconds; use about 8-12 non-tag lyric lines total, each as a short vocal phrase.
Do not summarize the plot, list setting nouns, copy distinctive brief/base-condition phrases, or simply add proper names.
Do not use literal title terms, character names, or quoted concept names; such mutation lyrics are discarded by a deterministic input guard.
Use newly invented metaphors, vows, sensory images, and emotional motion; keep the result singable."""
    attempts: list[dict[str, Any]] = []
    errors: list[str] = []
    parsed: dict[str, Any] = {}
    normalized: dict[str, Any] | None = None
    for attempt in range(3):
        retry_note = f"\nPrevious validation errors: {json.dumps(errors, ensure_ascii=False)}" if errors else ""
        start = time.time()
        raw = ""
        llm_error = None
        try:
            response = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": "You create original inspiration mutations for ACE-Step inputs. Return JSON only."},
                    {"role": "user", "content": base_prompt + retry_note},
                ],
                temperature=0.7,
                max_tokens=420,
            )
            raw = response.choices[0].message.content or ""
            parsed = extract_json(raw)
        except Exception as exc:  # pragma: no cover - cluster serving edge cases.
            llm_error = repr(exc)
            parsed = {}
        normalized, errors = validate_mutation_payload(parsed, base=base, plan=plan, brief=brief) if parsed else ({}, ["mutation returned no parseable JSON"])
        if llm_error:
            errors.append(llm_error)
        attempts.append(
            {
                "attempt": attempt,
                "raw_response": raw,
                "parsed": parsed,
                "validation_errors": errors,
                "elapsed_sec": round(time.time() - start, 3),
            }
        )
        if not errors:
            break
    if errors or normalized is None:
        artifact = {
            "raw_response": attempts[-1]["raw_response"] if attempts else "",
            "parsed": parsed,
            "mutation_valid": False,
            "mutation_skipped": True,
            "validation_errors": errors,
            "retry_count": max(0, len(attempts) - 1),
            "attempts": attempts,
            "lyric_strategy": base.lyric_strategy,
            "deterministic_creative_fallback_used": False,
        }
        return None, artifact
    parsed_caption = normalized["caption"]
    if base.lyric_strategy != "text" and VERBATIM_LYRIC_SUFFIX not in parsed_caption:
        parsed_caption += VERBATIM_LYRIC_SUFFIX
    mutated = replace(
        base,
        caption=parsed_caption,
        lyrics=normalized["lyrics"],
        bpm=int(normalized["bpm"]),
        keyscale=str(normalized["keyscale"]),
        seed=seed,
        batch_size=1,
    )
    artifact = {
        "raw_response": attempts[-1]["raw_response"] if attempts else "",
        "parsed": parsed,
        "mutation_valid": True,
        "mutation_skipped": False,
        "validation_errors": [],
        "retry_count": max(0, len(attempts) - 1),
        "attempts": attempts,
        "lyric_strategy": base.lyric_strategy,
        "deterministic_creative_fallback_used": False,
        "lyrics_literal_term_hits": literal_lyric_term_hits(str(parsed.get("lyrics") or ""), brief),
        "conditions": asdict(mutated),
    }
    return mutated, artifact


def conditions_from_candidate(candidate: dict[str, Any], fallback: AudioGenerationConditions) -> AudioGenerationConditions:
    raw = candidate.get("conditions")
    if not isinstance(raw, dict):
        return fallback
    fields = AudioGenerationConditions.__dataclass_fields__
    payload: dict[str, Any] = {}
    for name in fields:
        if name not in raw:
            payload[name] = getattr(fallback, name)
            continue
        value = raw[name]
        if name in {"target_arc", "segment_labels"} and isinstance(value, list):
            value = tuple(value)
        payload[name] = value
    try:
        return AudioGenerationConditions(**payload)
    except TypeError:
        return fallback


def maybe_a2_description(args: argparse.Namespace, wav_path: Path) -> tuple[str | None, dict[str, Any] | None]:
    if args.subjective_route != "a1+a2":
        return None, None
    description = describe_audio_with_qwen2_audio(wav_path, musicqa_gpu=args.musicqa_gpu)
    return description.text, asdict(description)


def run_brief(args: argparse.Namespace, brief_path: Path) -> dict[str, Any]:
    started = time.strftime("%Y%m%d_%H%M%S")
    brief_raw = load_json(brief_path)
    slug = str(brief_raw.get("slug") or brief_path.stem)
    run_dir = args.output_root / f"{slug}_{started}"
    run_dir.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(brief_path, run_dir / "brief.json")
    shutil.copyfile(brief_path, run_dir / "step1_kikaku_brief.json")
    config = {}
    for key, value in vars(args).items():
        if isinstance(value, Path):
            config[key] = str(value)
        elif isinstance(value, list):
            config[key] = [str(item) if isinstance(item, Path) else item for item in value]
        else:
            config[key] = value
    write_json(run_dir / "config.json", {**config, "brief": str(brief_path)})

    brief = load_brief(brief_path)
    try:
        plan, raw_plan, plan_elapsed = story_to_plan(
            brief,
            endpoint=args.endpoint,
            model=args.director_model,
            include_lyrics=True,
        )
    except Exception as exc:  # pragma: no cover - cluster serving edge cases.
        flag = {
            "status": "PLAN_FALLBACK_USED",
            "run_status": "failed_before_generation",
            "fallback_used": True,
            "reason": "story_to_plan failed; fixed/template fallback plans are disabled by next_plan NOW",
            "error": repr(exc),
            "brief": str(brief_path),
            "run_dir": str(run_dir),
            "updated_at": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
        }
        write_json(run_dir / "PLAN_FALLBACK_USED.json", flag)
        write_json(run_dir / "run_summary.json", flag)
        print(json.dumps(flag, ensure_ascii=False, indent=2, default=json_default))
        raise RuntimeError(f"PLAN_FALLBACK_USED for {brief_path}: {exc!r}") from exc
    try:
        llm_stage_plan = extract_json(raw_plan)
    except ValueError:
        llm_stage_plan = {"parse_error": "raw planner response was already validated but could not be re-parsed here"}
    write_json(run_dir / "plan.json", asdict(plan))
    write_json(run_dir / "plan_raw.json", {"raw_response": raw_plan, "elapsed_sec": round(plan_elapsed, 3), "fallback": None})
    write_json(
        run_dir / "step2_llm_plan.json",
        {
            "llm_stage_plan": llm_stage_plan,
            "derived_machine_plan": asdict(plan),
            "derived_from_stage_plan": plan.derived_from_stage_plan,
            "raw_response": raw_plan,
            "elapsed_sec": round(plan_elapsed, 3),
        },
    )

    symbolic_conditions, raw_conditions, conditions_elapsed = plan_to_conditions(
        plan=plan,
        seed=args.seed,
        endpoint=args.endpoint,
        model=args.director_model,
    )
    write_json(run_dir / "symbolic_conditions_for_controls.json", asdict(symbolic_conditions))
    write_json(run_dir / "symbolic_conditions_raw.json", {"raw_response": raw_conditions, "elapsed_sec": round(conditions_elapsed, 3), "fallback": None})

    objective_plan = objective_plan_from_music_plan(plan)
    official_fewshot_text = get_acestep_fewshot_text(brief=brief_raw, k=6)
    try:
        ace_input, ace_selector_artifact = select_ace_input(
            brief=brief_raw,
            plan=plan,
            conditions=symbolic_conditions,
            lyric_strategy=args.ace_lyric_style,
            endpoint=args.endpoint,
            model=args.director_model,
            duration_sec=args.duration_sec,
        )
    except Exception as exc:  # pragma: no cover - cluster serving edge cases.
        flag = {
            "status": "ACE_INPUT_SELECTOR_FAILED",
            "run_status": "failed_before_generation",
            "deterministic_creative_fallback_used": False,
            "error": repr(exc),
            "brief": str(brief_path),
            "run_dir": str(run_dir),
            "updated_at": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
        }
        write_json(run_dir / "ACE_INPUT_SELECTOR_FAILED.json", flag)
        write_json(run_dir / "run_summary.json", flag)
        print(json.dumps(flag, ensure_ascii=False, indent=2, default=json_default))
        raise
    ace_selected_controls = ace_input_selected_controls(ace_input)
    write_json(run_dir / "step3.0_ace_input_selector.json", ace_selector_artifact)
    write_json(run_dir / "ace_input_selector.json", ace_selector_artifact)
    ace_conditions = build_audio_conditions(
        brief_id=brief_path.stem,
        plan=plan,
        conditions=symbolic_conditions,
        seed=args.seed,
        duration_sec=args.duration_sec,
        batch_size=args.batch_size,
        model_variant=args.ace_model_variant,
        caption=ace_input["caption"],
        lyrics=ace_input["lyrics"],
        selected_controls=ace_selected_controls,
        selector_artifact=ace_selector_artifact,
        lyric_strategy=args.ace_lyric_style,
        thinking=args.ace_thinking,
        lm_model_path=args.ace_lm_model_path,
        use_cot_metas=args.ace_use_cot_metas,
        use_cot_caption=args.ace_use_cot_caption,
        use_cot_language=args.ace_use_cot_language,
    )
    write_json(run_dir / "initial_ace_conditions.json", asdict(ace_conditions))
    write_json(run_dir / "step3_ace_conditions.json", asdict(ace_conditions))
    if args.stop_after_step3:
        summary = {
            "brief": plan.title,
            "run_dir": str(run_dir),
            "run_status": "stopped_after_step3",
            "step3_ace_conditions": str(run_dir / "step3_ace_conditions.json"),
            "ace_input_selector_selected_controls": ace_selected_controls,
            "deterministic_creative_fallback_used": False,
        }
        write_json(run_dir / "run_summary.json", summary)
        return summary

    rounds: list[dict[str, Any]] = []
    elite: dict[str, Any] | None = None
    elite_subjective: dict[str, Any] | None = None
    for round_idx in range(args.rounds):
        round_dir = run_dir / f"round_{round_idx:02d}"
        round_dir.mkdir(parents=True, exist_ok=True)
        round_conditions = replace(
            ace_conditions,
            seed=ace_conditions.seed + round_idx * 100,
            batch_size=args.batch_size if ace_conditions.model_variant == "turbo" else 1,
        )
        write_json(round_dir / "conditions.json", asdict(round_conditions))
        summary = generate(round_conditions, round_dir / "base_generation", backend="acestep")
        write_json(round_dir / "base_generation_summary.json", asdict(summary))
        for candidate_idx, wav in enumerate(summary.wav_paths):
            copy_if_exists(Path(wav), round_dir / f"step4.1_base_candidate_{candidate_idx:02d}.wav")
        candidates = score_summary(
            summary=summary,
            objective_plan=objective_plan,
            conditions=round_conditions,
            role="base",
            out_dir=round_dir,
            lyric_alignment=args.lyric_alignment,
            demucs_device=args.demucs_device,
            whisper_device=args.whisper_device,
            whisper_compute_type=args.whisper_compute_type,
        )

        mutation_artifact: dict[str, Any] | None = None
        if args.inspiration_mutation:
            mutated, mutation_artifact = mutation_conditions(
                brief=brief_raw,
                plan=plan,
                base=round_conditions,
                endpoint=args.endpoint,
                model=args.director_model,
                seed=args.seed + round_idx * 1000 + 777,
            )
            write_json(round_dir / "inspiration_mutation.json", mutation_artifact)
            if mutated is not None:
                mutation_summary = generate(mutated, round_dir / "mutation_generation", backend="acestep")
                write_json(round_dir / "mutation_generation_summary.json", asdict(mutation_summary))
                if mutation_summary.wav_paths:
                    copy_if_exists(Path(mutation_summary.wav_paths[0]), round_dir / "step4.2_mutation_candidate.wav")
                candidates.extend(
                    score_summary(
                        summary=mutation_summary,
                        objective_plan=objective_plan,
                        conditions=mutated,
                        role="mutation",
                        out_dir=round_dir,
                        lyric_alignment=args.lyric_alignment,
                        demucs_device=args.demucs_device,
                        whisper_device=args.whisper_device,
                        whisper_compute_type=args.whisper_compute_type,
                    )
                )

        if not candidates:
            raise RuntimeError(f"no ACE candidates generated for {brief_path.stem} round {round_idx}")
        valid_candidates = [candidate for candidate in candidates if candidate_score(candidate) >= 0.0]
        if valid_candidates:
            selected = max(valid_candidates, key=candidate_selection_key)
            selected_for_revision_only = False
        else:
            selected = max(
                candidates,
                key=lambda candidate: (
                    float(candidate["objective"]["objective_score"]),
                    float(candidate.get("objective", {}).get("vocal", {}).get("lyric_adherence", 0.0)),
                ),
            )
            selected_for_revision_only = True
            selected["decision"]["revision_only"] = True
            selected["decision"]["revision_only_reason"] = "all candidates were desk-rejected; using least-bad candidate only to guide next inputs"
        selected["decision"]["selected"] = True
        if not selected_for_revision_only and (elite is None or candidate_selection_key(selected) > candidate_selection_key(elite)):
            elite = selected
            elite_subjective = None

        selected_conditions = conditions_from_candidate(selected, round_conditions)
        selected_ace_input = ace_input_from_conditions(selected_conditions)
        input_fit = judge_ace_input_fit(
            brief=brief_raw,
            plan=plan,
            ace_input=selected_ace_input,
            official_fewshot_text=official_fewshot_text,
            endpoint=args.endpoint,
            model=args.director_model,
        )
        qwen_listener = run_qwen_audio_listener(
            audio_path=Path(selected["wav"]),
            brief=brief_raw,
            plan=plan,
            ace_input=selected_ace_input,
            objective_summary=audio_a1_text(selected),
            endpoint=args.endpoint if args.subjective_route == "a1+a2" else None,
            model=args.director_model if args.subjective_route == "a1+a2" else None,
            musicqa_gpu=args.musicqa_gpu,
        )
        subjective_scores = compute_subjective_score(float(input_fit["input_fit_score"]), qwen_listener)
        reported_score = round(
            0.70 * float(selected["objective"]["objective_score"])
            + 0.30 * float(subjective_scores["subjective_score"]),
            3,
        )
        subjective = {
            "route": "minimal_v1_input_fit+qwen_listener",
            "input_fit": input_fit,
            "qwen_listener": qwen_listener,
            **subjective_scores,
            "reported_score": reported_score,
            "advisory_only": True,
            "selection_uses": "objective_score_only",
            "objective_feature_text": audio_a1_text(selected),
            "A3_kikaku_lyric_fit": {},
            "flags": [],
        }
        write_json(round_dir / "subjective.json", subjective)
        if elite is selected:
            elite_subjective = subjective
        revision_suggestions = collect_direct_revision_suggestions(
            selected=selected,
            input_fit=input_fit,
            listener=qwen_listener,
        )
        best_base = best_role(candidates, "base")
        mutation_candidate = best_role(candidates, "mutation")
        radar_paths = plot_round_radar(
            round_dir=round_dir,
            best_base=best_base,
            mutation=mutation_candidate,
            elite=elite,
            subjective=subjective,
        )
        round_record = {
            "round": round_idx,
            "round_dir": str(round_dir),
            "conditions": asdict(round_conditions),
            "selected_conditions": asdict(selected_conditions),
            "candidate_count": len(candidates),
            "valid_candidate_count": len(valid_candidates),
            "all_candidates_desk_rejected": not bool(valid_candidates),
            "selected_candidate": selected,
            "selected_for_revision_only": selected_for_revision_only,
            "selected_objective_score": selected["objective"]["objective_score"],
            "selected_arc_score": selected["objective"]["arc"]["score"],
            "selected_chorus_is_peak": selected["objective"]["arc"]["chorus_is_peak"],
            "input_fit_score": subjective_scores["input_fit_score"],
            "qwen_listener_score": subjective_scores["qwen_listener_score"],
            "subjective_score": subjective_scores["subjective_score"],
            "subjective_confidence": subjective_scores["subjective_confidence"],
            "reported_score": reported_score,
            "reported_score_note": "informational only; selection and elite update use objective_score",
            "elite_objective_score": elite["objective"]["objective_score"] if elite else None,
            "elite_wav": elite["wav"] if elite else None,
            "subjective": subjective,
            "revision_suggestions": revision_suggestions,
            "mutation": mutation_artifact,
            "radar": radar_paths,
        }
        rounds.append(round_record)
        write_json(round_dir / "round_selection.json", round_record)
        write_json(
            round_dir / "step5.1_objective_scores.json",
            {
                "round": round_idx,
                "scores": candidates,
                "best_base_candidate_id": best_base.get("candidate_id") if best_base else None,
                "mutation_candidate_id": mutation_candidate.get("candidate_id") if mutation_candidate else None,
                "elite_candidate_id": elite.get("candidate_id") if elite else None,
            },
        )
        write_json(round_dir / "step5.3_selected.json", round_record)
        write_json(round_dir / "step5.4_lyric_alignment.json", aggregate_lyric_alignment(candidates))

        if round_idx + 1 < args.rounds:
            next_ace_input, next_selector_artifact = select_ace_input(
                brief=brief_raw,
                plan=plan,
                conditions=symbolic_conditions,
                lyric_strategy=args.ace_lyric_style,
                endpoint=args.endpoint,
                model=args.director_model,
                duration_sec=args.duration_sec,
                prev_revision_suggestions=revision_suggestions,
            )
            next_selected_controls = ace_input_selected_controls(next_ace_input)
            ace_conditions = build_audio_conditions(
                brief_id=brief_path.stem,
                plan=plan,
                conditions=symbolic_conditions,
                seed=args.seed + (round_idx + 1) * 100,
                duration_sec=args.duration_sec,
                batch_size=args.batch_size,
                model_variant=selected_conditions.model_variant,
                caption=next_ace_input["caption"],
                lyrics=next_ace_input["lyrics"],
                selected_controls=next_selected_controls,
                selector_artifact=next_selector_artifact,
                lyric_strategy=args.ace_lyric_style,
                thinking=selected_conditions.thinking,
                lm_model_path=selected_conditions.lm_model_path,
                use_cot_metas=selected_conditions.use_cot_metas,
                use_cot_caption=selected_conditions.use_cot_caption,
                use_cot_language=selected_conditions.use_cot_language,
            )
            revision = {
                "revision_mode": "minimal_v1_direct_ace_input_regeneration",
                "previous_conditions": asdict(selected_conditions),
                "revision_suggestions": revision_suggestions,
                "ace_input_selector": next_selector_artifact,
                "next_ace_input": next_ace_input,
                "next_selected_controls": next_selected_controls,
                "next_conditions": asdict(ace_conditions),
                "deterministic_creative_fallback_used": False,
                "skipped_old_structured_control_patch_path": True,
                "selection_unchanged": "objective_score + lyric_adherence tie-break",
            }
            write_json(run_dir / f"revision_{round_idx:02d}_to_{round_idx + 1:02d}.json", revision)

    if elite is None:
        raise RuntimeError("loop ended without an elite candidate")
    final_dir = run_dir / "final"
    final_dir.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(Path(elite["wav"]), final_dir / "candidate.wav")
    shutil.copyfile(Path(elite["wav"]), run_dir / "step6.1_final_OP.wav")
    write_json(final_dir / "selected_candidate.json", elite)
    write_json(final_dir / "selected_subjective.json", elite_subjective or {})
    subjective_top3 = export_subjective_top3_artifacts(run_dir=run_dir, records=rounds)

    final_objective_for_name = {
        "objective_score": elite["objective"]["objective_score"],
        "sub_scores": {
            "arc": elite["objective"]["arc"]["score"],
            "hook": elite["objective"]["hook"]["score"],
            "congruence": elite["objective"]["congruence"]["score"],
            "soundness": elite["objective"]["soundness"]["score"],
        },
        "features": elite["features"],
    }
    track_name = name_track(
        brief=brief_raw,
        plan=asdict(plan),
        final_objective=final_objective_for_name,
        final_subjective=elite_subjective,
        endpoint=args.endpoint,
        model=args.director_model,
    )
    write_json(final_dir / "track_name.json", asdict(track_name))
    write_json(run_dir / "step6.2_final_name.json", asdict(track_name))

    curve = [
        {
            "round": item["round"],
            "selected_objective_score": item["selected_objective_score"],
            "selected_arc_score": item["selected_arc_score"],
            "selected_chorus_is_peak": item["selected_chorus_is_peak"],
            "input_fit_score": item.get("input_fit_score"),
            "qwen_listener_score": item.get("qwen_listener_score"),
            "subjective_score": item.get("subjective_score"),
            "subjective_confidence": item.get("subjective_confidence"),
            "reported_score": item.get("reported_score"),
            "elite_objective_score": item["elite_objective_score"],
        }
        for item in rounds
    ]
    summary = {
        "run_id": run_dir.name,
        "run_dir": str(run_dir),
        "brief": brief.title_working,
        "rounds": len(rounds),
        "objective_curve": curve,
        "selected_round": max(range(len(rounds)), key=lambda idx: float(rounds[idx]["elite_objective_score"] or -1.0)),
        "elite_objective_score": elite["objective"]["objective_score"],
        "elite_arc_score": elite["objective"]["arc"]["score"],
        "elite_chorus_is_peak": elite["objective"]["arc"]["chorus_is_peak"],
        "elite_wav": str(final_dir / "candidate.wav"),
        "elite_input_fit_score": (elite_subjective or {}).get("input_fit_score"),
        "elite_qwen_listener_score": (elite_subjective or {}).get("qwen_listener_score"),
        "elite_subjective_score": (elite_subjective or {}).get("subjective_score"),
        "elite_subjective_confidence": (elite_subjective or {}).get("subjective_confidence"),
        "elite_reported_score": (elite_subjective or {}).get("reported_score"),
        "subjective_advisory_only": True,
        "final_selection_policy": "objective_elite_preserved; subjective_top3_exported_from_legal_round_selected",
        "subjective_top3": subjective_top3.get("top3", []),
        "subjective_top3_dir": subjective_top3.get("artifact_dir"),
        "score_trends": subjective_top3.get("score_trends"),
        "elite_kikaku_lyric_fit": (elite_subjective or {}).get("A3_kikaku_lyric_fit", {}).get("kikaku_lyric_fit"),
        "elite_subjective_flags": (elite_subjective or {}).get("flags", []),
        "track_name": asdict(track_name),
    }
    write_json(run_dir / "objective_curve.json", curve)
    write_json(run_dir / "run_summary.json", summary)
    curve_paths = plot_loop_curve(run_dir, curve)
    summary["loop_curve"] = curve_paths
    write_json(run_dir / "run_summary.json", summary)
    write_chain_markdown(run_dir=run_dir, summary=summary, rounds=rounds, curve_paths=curve_paths)
    print(json.dumps(summary, ensure_ascii=False, indent=2, default=json_default))
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run ACE-Step audio gacha/revise loop.")
    parser.add_argument("--brief", type=Path, action="append", required=True)
    parser.add_argument("--output-root", type=Path, default=Path("outputs/loops"))
    parser.add_argument("--seed", type=int, default=20260602)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--duration-sec", type=float, default=75.0)
    parser.add_argument("--endpoint", default=DEFAULT_ENDPOINT)
    parser.add_argument("--director-model", default=DEFAULT_MODEL)
    parser.add_argument("--subjective-route", choices=["a1", "a1+a2"], default="a1")
    parser.add_argument("--musicqa-gpu")
    parser.add_argument("--inspiration-mutation", action="store_true")
    parser.add_argument("--lyric-alignment", action="store_true", help="Run Demucs->VAD->faster-whisper before scoring each candidate.")
    parser.add_argument("--demucs-device", default="cuda")
    parser.add_argument("--whisper-device", default="cuda")
    parser.add_argument("--whisper-compute-type", default="float16")
    parser.add_argument(
        "--ace-lyric-style",
        choices=["text", "text_verbatim", "kana", "kana_verbatim", "kana_simple_tags", "kana_short_hook"],
        default="text_verbatim",
        help="ACE lyric input formatting strategy; text_verbatim is the current human-listening preference.",
    )
    parser.add_argument(
        "--ace-model-variant",
        choices=["turbo", "sft"],
        default="turbo",
        help="ACE-Step checkpoint family. SFT uses the official default 50 inference steps.",
    )
    parser.add_argument("--ace-thinking", action="store_true", help="Enable ACE-Step's internal Songwriter/CoT path.")
    parser.add_argument("--ace-lm-model-path", default="", help="ACE-Step LM checkpoint name/path, e.g. acestep-5Hz-lm-1.7B.")
    parser.add_argument("--ace-use-cot-metas", action="store_true", help="Allow ACE-Step LM to rewrite/expand metadata.")
    parser.add_argument("--ace-use-cot-caption", action="store_true", help="Allow ACE-Step LM to rewrite/expand the caption.")
    parser.add_argument("--ace-use-cot-language", action="store_true", help="Allow ACE-Step LM to rewrite/expand language/lyrics semantics.")
    parser.add_argument("--stop-after-step3", action="store_true", help="Debug/smoke mode: stop after writing step3_ace_conditions.json.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.rounds < 1:
        raise ValueError("--rounds must be >= 1")
    if args.batch_size < 1:
        raise ValueError("--batch-size must be >= 1")
    model_dir = Path(os.environ.get("MODEL_DIR", "models"))
    os.environ.setdefault("HF_HOME", str(model_dir / "hf_cache"))
    os.environ.setdefault("HF_HUB_CACHE", str(model_dir / "hf_cache" / "hub"))
    os.environ.setdefault("TRANSFORMERS_CACHE", str(model_dir / "hf_cache" / "hub"))
    os.environ.setdefault("TORCH_HOME", str(model_dir / "torch_cache"))
    os.environ.setdefault("ACESTEP_CHECKPOINTS_DIR", str(model_dir / "acestep_checkpoints"))
    os.environ.setdefault("ACESTEP_DISABLE_TQDM", "1")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    args.output_root.mkdir(parents=True, exist_ok=True)
    summaries = [run_brief(args, brief_path) for brief_path in args.brief]
    manifest = {
        "started_at": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
        "brief_count": len(args.brief),
        "ace_lyric_style": args.ace_lyric_style,
        "summaries": summaries,
    }
    write_json(args.output_root / "manifest.json", manifest)


if __name__ == "__main__":
    main()
