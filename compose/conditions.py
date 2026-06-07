"""Music-plan to symbolic-generator conditions stage."""

from __future__ import annotations

import argparse
import json
import re
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

try:
    from openai import OpenAI
except ModuleNotFoundError:  # pragma: no cover - env-dependent fallback.
    from compose.llm_client import OpenAI

from compose.generate import GenerationConditions, SegmentCondition
from compose.lyrics import count_mora
from compose.plan import DEFAULT_ENDPOINT, DEFAULT_MODEL, MusicPlan, PlanSegment, normalize_instruments, validate_plan
from review.objective import plan_arc_to_unit, realized_arc_to_unit


def extract_json(text: str) -> dict[str, Any]:
    fenced = re.findall(r"```json\s*(.*?)```", text, flags=re.DOTALL)
    candidates = fenced if fenced else re.findall(r"\{.*\}", text, flags=re.DOTALL)
    for candidate in candidates:
        try:
            return json.loads(candidate.strip())
        except json.JSONDecodeError:
            continue
    raise ValueError(f"could not parse JSON from model output:\n{text}")


def load_plan(path: Path) -> MusicPlan:
    raw = json.loads(path.read_text())
    pseudo_brief = type("Brief", (), {"title_working": raw.get("source_brief_title", raw.get("title", ""))})()
    return validate_plan(raw, pseudo_brief)


def clamp(value: float, lo: float = -1.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, value))


def canonical_tempo_bpm(plan: MusicPlan) -> int:
    bucket = getattr(plan, "tempo_bucket", "")
    if bucket == "slow" or plan.tempo_range == {"min": 70, "max": 90}:
        return 80
    if bucket == "fast" or plan.tempo_range == {"min": 145, "max": 170}:
        return 160
    return 115


def validate_conditions(raw: dict[str, Any], plan: MusicPlan, seed: int) -> GenerationConditions:
    mode = str(raw.get("mode", plan.mode)).lower()
    if mode not in {"major", "minor", "ambiguous"}:
        raise ValueError("conditions.mode must be one of: major, minor, ambiguous")

    tempo = int(raw.get("tempo_bpm", canonical_tempo_bpm(plan)))
    if not 40 <= tempo <= 220:
        raise ValueError("conditions.tempo_bpm must stay within 40-220")

    arc = []
    for idx, item in enumerate(raw["arc"]):
        plan_segment = plan.arc[min(idx, len(plan.arc) - 1)]
        active = normalize_instruments(item.get("active_instruments", plan_segment.active_instruments))
        arc.append(
            SegmentCondition(
                label=str(item.get("label", f"segment_{idx + 1}")),
                bars=max(1, min(16, int(item["bars"]))),
                arousal=round(clamp(float(item["arousal"])), 3),
                active_instruments=active or plan_segment.active_instruments,
                rhythmic_density=str(item.get("rhythmic_density", plan_segment.rhythmic_density)),
                harmonic_color=str(item.get("harmonic_color", plan_segment.harmonic_color)),
                motif_role=str(item.get("motif_role", plan_segment.motif_role)),
            )
        )
    if not arc:
        raise ValueError("conditions.arc must contain at least one segment")

    hints = tuple(str(item).strip().lower() for item in raw.get("instrumentation_hints", plan.instrumentation_hints))
    hints = tuple(item for item in hints if item)
    if not hints:
        raise ValueError("conditions.instrumentation_hints must not be empty")

    derived_mora_counts: list[int] = []
    for segment in plan.arc:
        derived_mora_counts.append(
            sum(count_mora(line.reading_kana) for line in plan.lyrics if line.segment_label == segment.label)
        )
    raw_mora_counts = raw.get("lyric_mora_counts")
    if isinstance(raw_mora_counts, list) and len(raw_mora_counts) == len(plan.arc):
        lyric_mora_counts = tuple(max(0, int(value)) for value in raw_mora_counts)
    else:
        lyric_mora_counts = tuple(derived_mora_counts)
    motif_degrees_raw = raw.get("motif_degrees", plan.main_motif.scale_degrees)
    motif_rhythm_raw = raw.get("motif_rhythm", plan.main_motif.rhythm_beats)
    motif_degrees = tuple(max(0, min(6, int(value))) for value in list(motif_degrees_raw)[:8])
    motif_rhythm = tuple(max(0.25, min(2.0, float(value))) for value in list(motif_rhythm_raw)[: len(motif_degrees)])
    if len(motif_degrees) < 4:
        motif_degrees = plan.main_motif.scale_degrees
    if len(motif_rhythm) < len(motif_degrees):
        motif_rhythm = motif_rhythm + (0.5,) * (len(motif_degrees) - len(motif_rhythm))

    return GenerationConditions(
        title=str(raw.get("title", plan.title)),
        mode=mode,
        tempo_bpm=tempo,
        valence=round(clamp(float(raw.get("valence", plan.valence))), 3),
        arousal=round(clamp(float(raw.get("arousal", plan.arousal))), 3),
        arc=tuple(arc),
        instrumentation_hints=hints[:8],
        seed=seed,
        lyric_mora_counts=lyric_mora_counts,
        motif_degrees=motif_degrees,
        motif_rhythm=motif_rhythm,
    )


def feedback_nudge_conditions(
    conditions: GenerationConditions,
    plan: MusicPlan,
    objective: dict[str, Any],
    subjective: dict[str, Any],
) -> GenerationConditions:
    adjusted, _notes = feedback_adjust_conditions(conditions, plan, objective, subjective)
    return adjusted


def _judge_verdict(subjective: dict[str, Any], axis: str) -> str:
    return str(subjective.get("judge", {}).get(axis, {}).get("verdict", "not_run"))


def _subjective_text(subjective: dict[str, Any]) -> str:
    judge = subjective.get("judge", {})
    parts: list[str] = []
    for key in ("mood_base_match", "arc_match", "instrumentation_fit", "out_of_place"):
        value = judge.get(key, {})
        parts.append(str(value.get("verdict", "")))
        parts.append(str(value.get("reason", "")))
    parts.extend(str(item) for item in judge.get("suggested_changes", []))
    return " ".join(parts).lower()


def _parameterized_suggestions(subjective: dict[str, Any]) -> list[dict[str, Any]]:
    suggestions: list[dict[str, Any]] = []
    raw_items = subjective.get("judge", {}).get("suggested_changes", [])
    if not isinstance(raw_items, list):
        return suggestions

    for index, item in enumerate(raw_items):
        payload: dict[str, Any] | None = None
        if isinstance(item, dict):
            payload = item
        elif isinstance(item, str):
            text = item.strip()
            if "CONTROL_JSON:" in text:
                text = text.split("CONTROL_JSON:", 1)[1].strip()
            match = re.search(r"\{.*\}", text)
            if match:
                try:
                    payload = json.loads(match.group(0))
                except json.JSONDecodeError:
                    payload = None
        if not payload:
            continue

        param = payload.get("param")
        if isinstance(param, dict):
            payload = {**payload, **param}
        payload = dict(payload)
        payload["_source_index"] = index
        try:
            payload["priority"] = int(payload.get("priority", index + 1))
        except (TypeError, ValueError):
            payload["priority"] = index + 1
        suggestions.append(payload)
    return sorted(suggestions, key=lambda item: (int(item.get("priority", 99)), int(item.get("_source_index", 99))))


def _normalize_hint(hint: str) -> str:
    return str(hint).replace("_", " ").strip().lower()


def _segment_index_from_suggestion(suggestion: dict[str, Any], arc: list[SegmentCondition]) -> int | None:
    raw = suggestion.get("segment", suggestion.get("segment_index"))
    if raw is None:
        return None
    if isinstance(raw, int):
        if 1 <= raw <= len(arc):
            return raw - 1
        if 0 <= raw < len(arc):
            return raw
        return None
    text = _normalize_hint(str(raw))
    for idx, segment in enumerate(arc):
        if text == _normalize_hint(segment.label):
            return idx
    return None


def _apply_parameterized_suggestion(
    mode: str,
    tempo: int,
    arc: list[SegmentCondition],
    hints: tuple[str, ...],
    plan: MusicPlan,
    suggestion: dict[str, Any],
) -> tuple[str, int, list[SegmentCondition], tuple[str, ...], bool, tuple[str, ...]]:
    control = _normalize_hint(str(suggestion.get("control", "")))
    reason = str(suggestion.get("reason", "")).strip()
    reason_text = f"; reason={reason}" if reason else ""
    notes: list[str] = []
    changed = False

    if control == "mode set":
        requested = str(suggestion.get("mode", "")).lower()
        if requested in {"major", "minor", "ambiguous"} and requested != mode:
            notes.append(f"subjective_top_suggestion: mode {mode} -> {requested}{reason_text}")
            mode = requested
            changed = True
        elif requested:
            notes.append(f"subjective_top_suggestion: mode already {mode}{reason_text}")

    elif control in {"tempo bpm set", "tempo set"}:
        try:
            requested_tempo = int(suggestion.get("tempo_bpm", suggestion.get("tempo")))
        except (TypeError, ValueError):
            requested_tempo = tempo
        requested_tempo = int(max(plan.tempo_range["min"], min(plan.tempo_range["max"], requested_tempo)))
        if requested_tempo != tempo:
            notes.append(f"subjective_top_suggestion: tempo_bpm {tempo} -> {requested_tempo}{reason_text}")
            tempo = requested_tempo
            changed = True
        else:
            notes.append(f"subjective_top_suggestion: tempo_bpm already {tempo}{reason_text}")

    elif control in {"tempo bpm delta", "tempo delta"}:
        try:
            delta = int(round(float(suggestion.get("tempo_delta", suggestion.get("delta", 0)))))
        except (TypeError, ValueError):
            delta = 0
        requested_tempo = int(max(plan.tempo_range["min"], min(plan.tempo_range["max"], tempo + delta)))
        if requested_tempo != tempo:
            notes.append(f"subjective_top_suggestion: tempo_bpm {tempo} -> {requested_tempo}{reason_text}")
            tempo = requested_tempo
            changed = True

    elif control in {"segment arousal delta", "arousal delta"}:
        idx = _segment_index_from_suggestion(suggestion, arc)
        if idx is not None:
            try:
                delta = float(suggestion.get("arousal_delta", suggestion.get("delta", 0.0)))
            except (TypeError, ValueError):
                delta = 0.0
            segment = arc[idx]
            next_arousal = round(clamp(segment.arousal + delta), 3)
            if next_arousal != segment.arousal:
                notes.append(
                    f"subjective_top_suggestion: arc[{idx}:{segment.label}] {segment.arousal:.3f} -> "
                    f"{next_arousal:.3f}{reason_text}"
                )
                arc[idx] = SegmentCondition(
                    segment.label,
                    segment.bars,
                    next_arousal,
                    segment.active_instruments,
                    segment.rhythmic_density,
                    segment.harmonic_color,
                    segment.motif_role,
                )
                changed = True
            else:
                notes.append(
                    f"subjective_top_suggestion: arc[{idx}:{segment.label}] already at clamp limit {segment.arousal:.3f}{reason_text}"
                )

    elif control in {"segment arousal set", "arousal set"}:
        idx = _segment_index_from_suggestion(suggestion, arc)
        if idx is not None:
            try:
                requested_arousal = round(clamp(float(suggestion.get("arousal"))), 3)
            except (TypeError, ValueError):
                requested_arousal = arc[idx].arousal
            segment = arc[idx]
            if requested_arousal != segment.arousal:
                notes.append(
                    f"subjective_top_suggestion: arc[{idx}:{segment.label}] {segment.arousal:.3f} -> "
                    f"{requested_arousal:.3f}{reason_text}"
                )
                arc[idx] = SegmentCondition(
                    segment.label,
                    segment.bars,
                    requested_arousal,
                    segment.active_instruments,
                    segment.rhythmic_density,
                    segment.harmonic_color,
                    segment.motif_role,
                )
                changed = True

    elif control in {"add instrument", "add instrumentation"}:
        raw_instruments = suggestion.get("instrumentation_hints", suggestion.get("instrument", ""))
        if isinstance(raw_instruments, str):
            instruments = [_normalize_hint(raw_instruments)]
        elif isinstance(raw_instruments, list):
            instruments = [_normalize_hint(item) for item in raw_instruments]
        else:
            instruments = []
        merged = list(hints)
        for instrument in instruments:
            if instrument and instrument not in merged:
                merged.append(instrument)
                notes.append(f"subjective_top_suggestion: add instrument {instrument!r}{reason_text}")
                changed = True
        hints = tuple(merged[:8])

    elif control in {"remove instrument", "remove instrumentation"}:
        instrument = _normalize_hint(str(suggestion.get("instrument", "")))
        if instrument:
            filtered = tuple(hint for hint in hints if hint != instrument)
            if filtered != hints:
                notes.append(f"subjective_top_suggestion: remove instrument {instrument!r}{reason_text}")
                hints = filtered
                changed = True

    if not notes:
        axis = suggestion.get("axis", "unknown_axis")
        notes.append(f"subjective_top_suggestion: parsed but no supported control applied axis={axis!r} control={control!r}{reason_text}")
    return mode, tempo, arc, hints, changed, tuple(notes)


def feedback_adjust_conditions(
    conditions: GenerationConditions,
    plan: MusicPlan,
    objective: dict[str, Any],
    subjective: dict[str, Any],
    previous_conditions: GenerationConditions | None = None,
) -> tuple[GenerationConditions, tuple[str, ...]]:
    """Apply deterministic feedback edits after the LLM revision.

    This is intentionally small and inspectable: it converts objective failures
    and structured subjective verdicts into concrete condition changes, then
    returns notes so the run artifacts explain why round N+1 changed.
    """

    features = objective.get("features", {})
    realized = list(features.get("segment_arousal") or [])
    target = [segment.arousal for segment in plan.arc]
    target_unit = list(plan_arc_to_unit(tuple(target)))
    realized_unit = list(realized_arc_to_unit(tuple(float(value) for value in realized)))
    arc_verdict = _judge_verdict(subjective, "arc_match")
    mood_verdict = _judge_verdict(subjective, "mood_base_match")
    instrumentation_verdict = _judge_verdict(subjective, "instrumentation_fit")
    out_of_place = _judge_verdict(subjective, "out_of_place")
    subjective_text = _subjective_text(subjective)
    sub_scores = objective.get("sub_scores", {})
    arc_score = float(sub_scores.get("narrative_arc", sub_scores.get("arc", 1.0)))
    top_suggestion = next(iter(_parameterized_suggestions(subjective)), None)
    changed = False
    notes: list[str] = []

    mode = conditions.mode
    if mood_verdict == "mismatch" and plan.mode in {"major", "minor"} and mode != plan.mode:
        notes.append(f"mode: {mode} -> {plan.mode} because subjective mood verdict was mismatch")
        mode = plan.mode
        changed = True

    tempo = conditions.tempo_bpm
    detected_tempo = float(features.get("tempo_bpm") or tempo)
    tempo_score = 1.0 if plan.tempo_range["min"] <= detected_tempo <= plan.tempo_range["max"] else 0.0
    if tempo_score < 1.0:
        if detected_tempo < plan.tempo_range["min"]:
            next_tempo = canonical_tempo_bpm(plan)
        elif detected_tempo > plan.tempo_range["max"]:
            next_tempo = canonical_tempo_bpm(plan)
        else:
            next_tempo = tempo
        if next_tempo != tempo:
            notes.append(f"tempo_bpm: {tempo} -> {next_tempo} because objective tempo score was {tempo_score:.3f}")
            tempo = int(next_tempo)
            changed = True
    elif "increase the tempo" in subjective_text and plan.tempo_range["min"] <= detected_tempo <= plan.tempo_range["max"]:
        notes.append("tempo_bpm unchanged because objective tempo is already inside the plan range")

    next_arc = list(conditions.arc)
    hints = tuple(_normalize_hint(hint) for hint in conditions.instrumentation_hints)
    if top_suggestion:
        mode, tempo, next_arc, hints, suggestion_changed, suggestion_notes = _apply_parameterized_suggestion(
            mode=mode,
            tempo=tempo,
            arc=next_arc,
            hints=hints,
            plan=plan,
            suggestion=top_suggestion,
        )
        notes.extend(suggestion_notes)
        changed = changed or suggestion_changed

    if previous_conditions is not None and arc_score >= 0.95 and len(next_arc) == len(plan.arc):
        restored: list[SegmentCondition] = []
        for idx, segment in enumerate(next_arc):
            target_arousal = float(plan.arc[idx].arousal)
            previous_segment = previous_conditions.arc[idx] if idx < len(previous_conditions.arc) else segment
            moved_away = abs(segment.arousal - target_arousal) > abs(previous_segment.arousal - target_arousal) + 0.05
            if moved_away:
                notes.append(
                    f"arc[{idx}:{segment.label}]: restore {segment.arousal:.3f} -> "
                    f"{previous_segment.arousal:.3f} because hard narrative_arc is already {arc_score:.3f}"
                )
                restored.append(
                    SegmentCondition(
                        segment.label,
                        segment.bars,
                        previous_segment.arousal,
                        segment.active_instruments,
                        segment.rhythmic_density,
                        segment.harmonic_color,
                        segment.motif_role,
                    )
                )
                changed = True
            else:
                restored.append(segment)
        next_arc = restored

    adjusted_arc = []
    arc_needs_work = (
        arc_score < 0.995
        or arc_verdict in {"partial", "mismatch"}
        or "flat" in subjective_text
        or "no noticeable change" in subjective_text
        or "dynamic arc" in subjective_text
    )
    for idx, segment in enumerate(next_arc):
        arousal = segment.arousal
        if idx < len(realized_unit) and idx < len(target_unit) and arc_needs_work:
            delta = float(realized_unit[idx]) - float(target_unit[idx])
            if abs(delta) > 0.12:
                next_arousal = round(clamp(arousal - 1.2 * delta), 3)
                if next_arousal != round(arousal, 3):
                    notes.append(
                        f"arc[{idx}:{segment.label}]: {arousal:.3f} -> {next_arousal:.3f} "
                        f"because realized_unit {realized_unit[idx]:.3f} vs target_unit {target_unit[idx]:.3f}"
                    )
                arousal = next_arousal
                changed = True
        adjusted_arc.append(
            SegmentCondition(
                label=segment.label,
                bars=segment.bars,
                arousal=round(arousal, 3),
                active_instruments=segment.active_instruments,
                rhythmic_density=segment.rhythmic_density,
                harmonic_color=segment.harmonic_color,
                motif_role=segment.motif_role,
            )
        )
    next_arc = adjusted_arc

    if len(next_arc) >= 2 and realized_unit and target_unit:
        target_range = max(target_unit) - min(target_unit)
        realized_range = max(realized_unit) - min(realized_unit)
        if target_range > 0.35 and realized_range < 0.18 and (
            arc_verdict == "mismatch" or "flat" in subjective_text or "no noticeable change" in subjective_text
        ):
            low_idx = target_unit.index(min(target_unit))
            high_idx = target_unit.index(max(target_unit))
            widened = list(next_arc)
            low = widened[low_idx]
            high = widened[high_idx]
            low_arousal = round(clamp(min(low.arousal, 2.0 * target_unit[low_idx] - 1.0 - 0.25)), 3)
            high_arousal = round(clamp(max(high.arousal, 2.0 * target_unit[high_idx] - 1.0 + 0.15)), 3)
            if low_arousal != low.arousal:
                notes.append(
                    f"arc dynamic range: lower {low.label} to {low_arousal:.3f} "
                    f"because realized range {realized_range:.3f} is flat vs target range {target_range:.3f}"
                )
                widened[low_idx] = SegmentCondition(
                    low.label,
                    low.bars,
                    low_arousal,
                    low.active_instruments,
                    low.rhythmic_density,
                    low.harmonic_color,
                    low.motif_role,
                )
                changed = True
            if high_arousal != high.arousal:
                notes.append(
                    f"arc dynamic range: raise {high.label} to {high_arousal:.3f} "
                    f"because realized range {realized_range:.3f} is flat vs target range {target_range:.3f}"
                )
                widened[high_idx] = SegmentCondition(
                    high.label,
                    high.bars,
                    high_arousal,
                    high.active_instruments,
                    high.rhythmic_density,
                    high.harmonic_color,
                    high.motif_role,
                )
                changed = True
            next_arc = widened

    if instrumentation_verdict in {"partial", "mismatch"} or out_of_place == "major_issue":
        merged = list(hints)
        for hint in plan.instrumentation_hints:
            normalized = _normalize_hint(hint)
            if normalized and normalized not in merged:
                merged.append(normalized)
                notes.append(f"instrumentation: add missing plan hint {normalized!r}")
                changed = True
        if instrumentation_verdict == "mismatch" or "replace" in subjective_text:
            plan_first = [_normalize_hint(hint) for hint in plan.instrumentation_hints]
            tail = [hint for hint in merged if hint not in plan_first]
            reordered = tuple((plan_first + tail)[:8])
            if reordered != tuple(merged[:8]):
                notes.append("instrumentation: prioritize plan hints because subjective instrumentation verdict was weak")
                changed = True
            hints = reordered
        else:
            hints = tuple(merged[:8])

    if not changed and hints == conditions.instrumentation_hints:
        return conditions, tuple(notes)
    adjusted = GenerationConditions(
        title=conditions.title,
        mode=mode,
        tempo_bpm=tempo,
        valence=conditions.valence,
        arousal=conditions.arousal,
        arc=tuple(next_arc),
        instrumentation_hints=hints,
        seed=conditions.seed,
        lyric_mora_counts=conditions.lyric_mora_counts,
        motif_degrees=conditions.motif_degrees,
        motif_rhythm=conditions.motif_rhythm,
    )
    return adjusted, tuple(notes)


SYSTEM_PROMPT = """You translate a high-level anime OP music plan into concrete symbolic MIDI generator controls.
The generator is a temporary deterministic scaffold, so controls must be explicit: mode, one tempo, segment bars, segment arousal, and instrument hints.
Return only JSON matching the requested schema."""


def plan_segment_summary(segment: PlanSegment) -> dict[str, Any]:
    return {
        "label": segment.label,
        "narrative_function": segment.narrative_function,
        "bars": segment.bars,
        "valence": segment.valence,
        "arousal": segment.arousal,
        "active_instruments": list(segment.active_instruments),
        "rhythmic_density": segment.rhythmic_density,
        "harmonic_color": segment.harmonic_color,
        "motif_role": segment.motif_role,
        "arrangement_reason": segment.arrangement_reason,
    }


def build_conditions_prompt(plan: MusicPlan, seed: int) -> str:
    lyric_mora_counts = [
        sum(count_mora(line.reading_kana) for line in plan.lyrics if line.segment_label == segment.label)
        for segment in plan.arc
    ]
    plan_json = {
        "title": plan.title,
        "genre_tone": plan.genre_tone,
        "target_emotion": plan.target_emotion,
        "valence": plan.valence,
        "arousal": plan.arousal,
        "mode": plan.mode,
        "tempo_range": plan.tempo_range,
        "main_motif": asdict(plan.main_motif),
        "arc": [plan_segment_summary(segment) for segment in plan.arc],
        "lyric_mora_counts": lyric_mora_counts,
        "instrumentation_hints": list(plan.instrumentation_hints),
        "chord_tendency": plan.chord_tendency,
    }
    return f"""Convert this music plan into generator conditions.

MUSIC PLAN JSON:
```json
{json.dumps(plan_json, indent=2)}
```

Return ONLY compact JSON with this schema:
{{
  "title": "short ASCII-safe title",
  "mode": "major|minor|ambiguous",
  "tempo_bpm": integer,
  "valence": -1.0 to 1.0,
  "arousal": -1.0 to 1.0,
  "motif_degrees": [copy/adapt main_motif scale_degrees],
  "motif_rhythm": [copy/adapt main_motif rhythm_beats],
  "arc": [
    {{"label": "snake_case", "bars": integer, "arousal": -1.0 to 1.0, "active_instruments": ["lead", "harmony"], "rhythmic_density": "sparse|steady|driving|eruption", "harmonic_color": "dark|unstable|warm|bright|resolved", "motif_role": "introduce|develop|thin|hook|resolve"}}
  ],
  "instrumentation_hints": ["2-6 lowercase hints"],
  "lyric_mora_counts": [integer mora count per arc segment],
  "seed": {seed}
}}

Rules:
- Choose tempo_bpm inside tempo_range, near the center unless the arc strongly suggests otherwise.
- Preserve the plan arc shape and labels.
- Preserve per-segment arrangement: active instruments, density, harmonic color, and motif role.
- Do not maximize instrument count; sparse segments must stay sparse and fuller sections must be justified by the plan.
- Preserve the main motif so the hook can recur.
- Set lyric_mora_counts from the plan's Japanese lyric readings, one integer per arc segment.
- Total bars should match the plan unless a small adjustment improves playability.
- Instrument hints must use generator-friendly terms such as brass, distorted guitar, synth, piano, strings, acoustic, bass, drums."""


def plan_to_conditions(
    plan: MusicPlan,
    seed: int = 0,
    endpoint: str = DEFAULT_ENDPOINT,
    model: str = DEFAULT_MODEL,
    max_tokens: int = 520,
) -> tuple[GenerationConditions, str, float]:
    del endpoint, model, max_tokens
    start = time.time()
    raw = {
        "title": plan.title,
        "mode": plan.mode,
        "tempo_bpm": canonical_tempo_bpm(plan),
        "valence": plan.valence,
        "arousal": plan.arousal,
        "motif_degrees": list(plan.main_motif.scale_degrees),
        "motif_rhythm": list(plan.main_motif.rhythm_beats),
        "arc": [
            {
                "label": segment.label,
                "bars": segment.bars,
                "arousal": segment.arousal,
                "active_instruments": list(segment.active_instruments),
                "rhythmic_density": segment.rhythmic_density,
                "harmonic_color": segment.harmonic_color,
                "motif_role": segment.motif_role,
            }
            for segment in plan.arc
        ],
        "instrumentation_hints": list(plan.instrumentation_hints),
        "lyric_mora_counts": [
            sum(count_mora(line.reading_kana) for line in plan.lyrics if line.segment_label == segment.label)
            for segment in plan.arc
        ],
        "seed": seed,
        "deterministic_derivation": True,
        "source": "stage_direction_derived_music_plan",
        "tempo_bucket": getattr(plan, "tempo_bucket", ""),
        "ordinal_proxy": getattr(plan, "ordinal_proxy", False),
    }
    raw_text = json.dumps(raw, ensure_ascii=False, separators=(",", ":"))
    return validate_conditions(raw, plan, seed), raw_text, time.time() - start


REVISION_SYSTEM_PROMPT = """You revise symbolic MIDI generator conditions from the previous round's review.
The story music plan is fixed and remains the scoring target. Do not change the plan; change only the next generator conditions.
Use the objective review as hard feedback and the subjective review as advisory feedback. Return only JSON matching the conditions schema."""


def build_revision_prompt(
    plan: MusicPlan,
    previous_conditions: GenerationConditions,
    objective: dict[str, Any],
    subjective: dict[str, Any],
    seed: int,
) -> str:
    plan_json = {
        "title": plan.title,
        "mode": plan.mode,
        "tempo_range": plan.tempo_range,
        "valence": plan.valence,
        "arousal": plan.arousal,
        "arc": [plan_segment_summary(segment) for segment in plan.arc],
        "instrumentation_hints": list(plan.instrumentation_hints),
        "main_motif": asdict(plan.main_motif),
    }
    compact_objective = {
        "objective_score": objective.get("objective_score"),
        "passed": objective.get("passed"),
        "threshold": objective.get("threshold"),
        "sub_scores": objective.get("sub_scores"),
        "features": {
            key: objective.get("features", {}).get(key)
            for key in (
                "tempo_bpm",
                "detected_key",
                "detected_mode",
                "program_numbers",
                "segment_arousal",
                "segment_note_density",
                "segment_rms",
            )
        },
    }
    judge = subjective.get("judge", {})
    compact_subjective = {
        "route": subjective.get("route"),
        "verdicts": {
            key: (judge.get(key, {}) or {}).get("verdict")
            for key in ("mood_base_match", "arc_match", "instrumentation_fit", "out_of_place")
        },
        "suggested_changes": judge.get("suggested_changes", []),
        "major_issue": judge.get("major_issue", False),
    }
    return f"""Revise the generator conditions for the next round.

MUSIC PLAN JSON (fixed target):
```json
{json.dumps(plan_json, separators=(",", ":"))}
```

PREVIOUS CONDITIONS:
```json
{json.dumps(asdict(previous_conditions), separators=(",", ":"))}
```

OBJECTIVE REVIEW JSON (hard verifier feedback):
```json
{json.dumps(compact_objective, separators=(",", ":"))}
```

SUBJECTIVE REVIEW JSON (advisory critique):
```json
{json.dumps(compact_subjective, separators=(",", ":"))}
```

Return ONLY compact JSON with this schema:
{{
  "title": "short ASCII-safe title",
  "mode": "major|minor|ambiguous",
  "tempo_bpm": integer,
  "valence": -1.0 to 1.0,
  "arousal": -1.0 to 1.0,
  "motif_degrees": [4-8 integers],
  "motif_rhythm": [4-8 beat durations],
  "arc": [
    {{"label": "snake_case", "bars": integer, "arousal": -1.0 to 1.0, "active_instruments": ["lead", "harmony"], "rhythmic_density": "sparse|steady|driving|eruption", "harmonic_color": "dark|unstable|warm|bright|resolved", "motif_role": "introduce|develop|thin|hook|resolve"}}
  ],
  "instrumentation_hints": ["2-6 lowercase hints"],
  "lyric_mora_counts": [integer mora count per arc segment],
  "seed": {seed}
}}

Revision rules:
- Preserve the plan's segment count and labels unless the previous conditions already used the plan labels.
- Preserve the main motif and per-segment arrangement unless a review finding clearly asks for a change.
- Keep low-energy segments sparse; do not pile on instruments just to raise score.
- Preserve lyric_mora_counts from the fixed plan; do not invent English lyric controls.
- Keep tempo_bpm inside the plan tempo_range.
- If mode score is weak and plan mode is not ambiguous, switch to the plan mode.
- If narrative_arc is weak, move segment arousal values toward the plan arc values while keeping a musically clear shape.
- If subjective suggested_changes contain CONTROL_JSON, reflect the top-priority control in your returned conditions.
- If instrumentation is weak, include missing concrete hints from the plan, using spaces rather than underscores.
- Avoid random unrelated changes; each change should address a review finding."""


def revise_conditions(
    plan: MusicPlan,
    previous_conditions: GenerationConditions,
    objective: dict[str, Any],
    subjective: dict[str, Any],
    seed: int,
    endpoint: str = DEFAULT_ENDPOINT,
    model: str = DEFAULT_MODEL,
    max_tokens: int = 360,
) -> tuple[GenerationConditions, str, float]:
    conditions, raw_text, elapsed, _notes = revise_conditions_with_notes(
        plan=plan,
        previous_conditions=previous_conditions,
        objective=objective,
        subjective=subjective,
        seed=seed,
        endpoint=endpoint,
        model=model,
        max_tokens=max_tokens,
    )
    return conditions, raw_text, elapsed


def revise_conditions_with_notes(
    plan: MusicPlan,
    previous_conditions: GenerationConditions,
    objective: dict[str, Any],
    subjective: dict[str, Any],
    seed: int,
    endpoint: str = DEFAULT_ENDPOINT,
    model: str = DEFAULT_MODEL,
    max_tokens: int = 360,
) -> tuple[GenerationConditions, str, float, tuple[str, ...]]:
    client = OpenAI(base_url=endpoint, api_key="EMPTY")
    start = time.time()
    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": REVISION_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": build_revision_prompt(plan, previous_conditions, objective, subjective, seed),
            },
        ],
        temperature=0,
        max_tokens=max_tokens,
    )
    elapsed = time.time() - start
    raw_text = response.choices[0].message.content or ""
    conditions = validate_conditions(extract_json(raw_text), plan, seed)
    adjusted, notes = feedback_adjust_conditions(
        conditions,
        plan,
        objective,
        subjective,
        previous_conditions=previous_conditions,
    )
    return adjusted, raw_text, elapsed, notes


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate symbolic generator conditions from a music plan.")
    parser.add_argument("--plan-json", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--raw-out", type=Path)
    parser.add_argument("--endpoint", default=DEFAULT_ENDPOINT)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--max-tokens", type=int, default=520)
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    plan = load_plan(args.plan_json)
    conditions, raw_text, elapsed = plan_to_conditions(
        plan=plan,
        seed=args.seed,
        endpoint=args.endpoint,
        model=args.model,
        max_tokens=args.max_tokens,
    )
    payload = asdict(conditions)
    write_json(args.out, payload)
    if args.raw_out:
        write_json(args.raw_out, {"raw_response": raw_text})
    print(
        json.dumps(
            {
                "conditions_json": str(args.out),
                "title": conditions.title,
                "mode": conditions.mode,
                "tempo_bpm": conditions.tempo_bpm,
                "arc": [asdict(segment) for segment in conditions.arc],
                "instrumentation_hints": conditions.instrumentation_hints,
                "elapsed_sec": round(elapsed, 3),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
