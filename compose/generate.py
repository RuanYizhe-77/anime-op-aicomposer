"""Conditioned symbolic MIDI generator for the AI Composer POC.

This first backend is intentionally deterministic and lightweight. It gives the
pipeline a controllable `generate(conditions) -> MIDI` seam while model-backed
symbolic generators are evaluated behind the same interface.
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import random
import struct
import sys
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable


TICKS_PER_BEAT = 480
BEATS_PER_BAR = 4
DRUM_CHANNEL = 9
DEFAULT_AMT_MODEL = "stanford-crfm/music-large-800k"
_MODEL_DIR = Path(os.environ.get("MODEL_DIR", "models"))
DEFAULT_HF_HOME = str(_MODEL_DIR / "hf_cache")
DEFAULT_TEXT2MIDI_REPO = "/tmp/aicomposer_symbolic_probe/text2midi"
_AMT_MODEL_CACHE: dict[tuple[str, str], object] = {}
_TEXT2MIDI_CACHE: dict[tuple[str, bool], dict[str, Any]] = {}


@dataclass(frozen=True)
class SegmentCondition:
    """Target musical energy for one timeline segment."""

    label: str
    bars: int
    arousal: float
    active_instruments: tuple[str, ...] = ()
    rhythmic_density: str = "steady"
    harmonic_color: str = "neutral"
    motif_role: str = "develop"


@dataclass(frozen=True)
class GenerationConditions:
    """Small, explicit control surface for symbolic generation."""

    title: str
    mode: str
    tempo_bpm: int
    valence: float
    arousal: float
    arc: tuple[SegmentCondition, ...]
    instrumentation_hints: tuple[str, ...]
    seed: int = 0
    lyric_mora_counts: tuple[int, ...] = ()
    motif_degrees: tuple[int, ...] = (0, 2, 4, 3, 2, 5)
    motif_rhythm: tuple[float, ...] = (0.5, 0.5, 0.5, 0.5, 0.5, 0.5)


@dataclass(frozen=True)
class MidiSummary:
    """Machine-readable smoke-test summary for generated MIDI."""

    midi_path: str
    title: str
    mode: str
    tempo_bpm: int
    total_bars: int
    total_seconds: float
    tracks: tuple[str, ...]
    note_count: int
    motif_degrees: tuple[int, ...] = ()
    arrangement: tuple[dict[str, object], ...] = ()


@dataclass(frozen=True)
class MidiEvent:
    tick: int
    data: bytes


def clamp(value: float, lo: float = -1.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, value))


def vlq(value: int) -> bytes:
    """Encode an integer as a MIDI variable-length quantity."""

    if value < 0:
        raise ValueError("VLQ value must be non-negative")
    out = [value & 0x7F]
    value >>= 7
    while value:
        out.insert(0, (value & 0x7F) | 0x80)
        value >>= 7
    return bytes(out)


def make_track(events: Iterable[MidiEvent], name: str | None = None) -> bytes:
    body = bytearray()
    last_tick = 0

    ordered = []
    if name is not None:
        encoded_name = name.encode("ascii", errors="ignore")[:64]
        ordered.append(MidiEvent(0, b"\xff\x03" + vlq(len(encoded_name)) + encoded_name))
    ordered.extend(sorted(events, key=lambda event: (event.tick, event.data[0])))

    for event in ordered:
        if event.tick < last_tick:
            raise ValueError("MIDI events must be sorted by nondecreasing tick")
        body += vlq(event.tick - last_tick)
        body += event.data
        last_tick = event.tick
    body += vlq(0) + b"\xff\x2f\x00"
    return b"MTrk" + struct.pack(">I", len(body)) + bytes(body)


def note_events(
    channel: int,
    pitch: int,
    start_tick: int,
    duration_ticks: int,
    velocity: int,
) -> list[MidiEvent]:
    velocity = max(1, min(127, velocity))
    return [
        MidiEvent(start_tick, bytes([0x90 | channel, pitch, velocity])),
        MidiEvent(start_tick + duration_ticks, bytes([0x80 | channel, pitch, 0])),
    ]


def program_event(channel: int, program: int) -> MidiEvent:
    return MidiEvent(0, bytes([0xC0 | channel, max(0, min(127, program))]))


def control_event(channel: int, control: int, value: int) -> MidiEvent:
    return MidiEvent(0, bytes([0xB0 | channel, control, max(0, min(127, value))]))


def tempo_track(tempo_bpm: int, title: str) -> bytes:
    tempo_us = int(60_000_000 / tempo_bpm)
    title_bytes = title.encode("ascii", errors="ignore")[:64]
    events = [
        MidiEvent(0, b"\xff\x03" + vlq(len(title_bytes)) + title_bytes),
        MidiEvent(0, b"\xff\x58\x04\x04\x02\x18\x08"),
        MidiEvent(0, b"\xff\x51\x03" + tempo_us.to_bytes(3, "big")),
    ]
    return make_track(events)


def scale_for_mode(mode: str) -> tuple[int, ...]:
    if mode == "minor":
        return (0, 2, 3, 5, 7, 8, 10)
    if mode == "major":
        return (0, 2, 4, 5, 7, 9, 11)
    return (0, 2, 3, 5, 7, 9, 10)


def chord_progression(mode: str, valence: float) -> tuple[tuple[int, ...], ...]:
    if mode == "major" and valence >= 0:
        return ((0, 4, 7), (7, 11, 14), (9, 12, 16), (5, 9, 12))
    if mode == "major":
        return ((9, 12, 16), (5, 9, 12), (0, 4, 7), (7, 11, 14))
    if valence < -0.25:
        return ((0, 3, 7), (8, 12, 15), (5, 8, 12), (10, 14, 17))
    return ((0, 3, 7), (5, 9, 12), (8, 12, 15), (7, 10, 14))


def instrument_program(hints: tuple[str, ...], role: str) -> int:
    joined = " ".join(hints).lower().replace("_", " ")
    if role == "lead":
        if "brass" in joined:
            return 61
        if "guitar" in joined or "distorted" in joined:
            return 30
        if "synth" in joined:
            return 80
        return 81
    if role == "pad":
        if "strings" in joined:
            return 48
        if "piano" in joined:
            return 0
        return 89
    if role == "bass":
        return 33
    return 0


def hint_text(hints: tuple[str, ...]) -> str:
    return " ".join(hints).lower().replace("_", " ")


def has_hint(hints: tuple[str, ...], *needles: str) -> bool:
    text = hint_text(hints)
    return any(needle in text for needle in needles)


def wants_light_percussion(hints: tuple[str, ...]) -> bool:
    text = hint_text(hints)
    return "light percussion" in text or ("percussion" in text and "drum" not in text)


def wants_heavy_drums(hints: tuple[str, ...]) -> bool:
    text = hint_text(hints)
    return "drum" in text and not wants_light_percussion(hints)


def arousal_to_energy(arousal: float) -> float:
    """Map generator arousal controls to direct 0..1 performance energy.

    The story->plan->conditions path emits 0..1 arousal. Revisions may push
    below zero when asking for extra quiet; generation treats those as silence
    rather than legacy -1..1 valence/arousal values.
    """

    return max(0.0, min(1.0, arousal))


def root_pitch_for_bar(bar: int, conditions: GenerationConditions) -> int:
    progression = chord_progression(conditions.mode, conditions.valence)
    chord = progression[bar % len(progression)]
    return 48 + chord[0]


def segment_chord(conditions: GenerationConditions, segment: SegmentCondition, bar: int) -> tuple[int, ...]:
    color = segment.harmonic_color.lower()
    if "bright" in color or "resolved" in color:
        progression = chord_progression("major", max(conditions.valence, 0.3))
    elif "dark" in color:
        progression = ((0, 3, 7), (1, 5, 8), (8, 12, 15), (10, 14, 17))
    elif "unstable" in color:
        progression = ((0, 3, 7), (6, 10, 13), (5, 8, 12), (1, 5, 8))
    elif "warm" in color:
        progression = ((0, 4, 7), (9, 12, 16), (5, 9, 12), (7, 11, 14))
    else:
        progression = chord_progression(conditions.mode, conditions.valence)
    return progression[bar % len(progression)]


def bar_start(bar: int) -> int:
    return bar * BEATS_PER_BAR * TICKS_PER_BEAT


def motif_pitch(scale: tuple[int, ...], degree: int, base: int = 72, octave: int = 0) -> int:
    return base + scale[degree % len(scale)] + 12 * octave


def lyric_positions_for_bar(local_bar: int, segment_bars: int, target_mora: int) -> tuple[int, ...] | None:
    if target_mora <= 0 or segment_bars <= 0:
        return None
    base = target_mora // segment_bars
    extra = 1 if local_bar < target_mora % segment_bars else 0
    count = max(1, min(BEATS_PER_BAR * 2, base + extra))
    if count == 1:
        return (0,)
    positions: list[int] = []
    for idx in range(count):
        slot = int(round(idx * (BEATS_PER_BAR * 2 - 1) / max(1, count - 1)))
        if slot not in positions:
            positions.append(slot)
    candidate = 0
    while len(positions) < count and candidate < BEATS_PER_BAR * 2:
        if candidate not in positions:
            positions.append(candidate)
        candidate += 1
    return tuple(sorted(positions[:count]))


def normalize_instrument_name(name: str) -> str:
    value = name.strip().lower().replace("_", " ")
    if value in {"vocals", "voice", "melody"}:
        return "lead"
    if value in {"light drums", "percussion"}:
        return "drums"
    if "guitar" in value:
        return "guitar"
    return value


def active_instruments(segment: SegmentCondition, hints: tuple[str, ...], energy: float) -> set[str]:
    if segment.active_instruments:
        active = {normalize_instrument_name(item) for item in segment.active_instruments}
    elif energy < 0.35:
        active = {"lead", "harmony"}
    elif energy < 0.72:
        active = {"lead", "harmony", "bass", "drums"}
    else:
        active = {"lead", "harmony", "bass", "drums"}
        if has_hint(hints, "guitar", "distorted"):
            active.add("guitar")
        if has_hint(hints, "brass"):
            active.add("brass")
        if has_hint(hints, "synth"):
            active.add("synth")
    active.add("lead")
    if len(active) > 6:
        priority = ["lead", "harmony", "bass", "drums", "guitar", "brass", "synth", "strings", "piano"]
        active = set([item for item in priority if item in active][:6])
    return active


def motif_positions_for_bar(
    local_bar: int,
    segment: SegmentCondition,
    energy: float,
    motif_rhythm: tuple[float, ...],
    target_mora: int,
) -> tuple[int, ...]:
    lyric_positions = lyric_positions_for_bar(local_bar, segment.bars, target_mora)
    if lyric_positions is not None:
        return lyric_positions

    density = segment.rhythmic_density.lower()
    role = segment.motif_role.lower()
    if "sparse" in density or "thin" in role:
        limit = 2 if local_bar % 2 == 0 else 1
    elif "eruption" in density or "hook" in role:
        limit = BEATS_PER_BAR * 2
    elif "driving" in density:
        limit = 6
    else:
        limit = 4

    positions: list[int] = []
    tick = 0.0
    for dur in motif_rhythm:
        if 0 <= tick < BEATS_PER_BAR:
            slot = int(round(tick * 2))
            if slot not in positions:
                positions.append(slot)
        tick += max(0.25, dur)
        if len(positions) >= limit:
            break
    if not positions:
        positions = [0]
    if energy > 0.82 and "hook" in role:
        positions = list(range(BEATS_PER_BAR * 2))
    return tuple(sorted(pos for pos in positions if 0 <= pos < BEATS_PER_BAR * 2))


def build_tracks(conditions: GenerationConditions) -> tuple[list[bytes], MidiSummary]:
    rng = random.Random(conditions.seed)
    total_bars = sum(segment.bars for segment in conditions.arc)
    total_ticks = total_bars * BEATS_PER_BAR * TICKS_PER_BEAT
    seconds = total_bars * BEATS_PER_BAR * 60.0 / conditions.tempo_bpm
    scale = scale_for_mode(conditions.mode)
    progression = chord_progression(conditions.mode, conditions.valence)
    tracks = [tempo_track(conditions.tempo_bpm, conditions.title)]
    light_percussion = wants_light_percussion(conditions.instrumentation_hints)
    heavy_drums = wants_heavy_drums(conditions.instrumentation_hints)

    lead_events = [
        program_event(0, instrument_program(conditions.instrumentation_hints, "lead")),
        control_event(0, 7, 100),
        control_event(0, 10, 68),
    ]
    chord_events = [
        program_event(1, instrument_program(conditions.instrumentation_hints, "pad")),
        control_event(1, 7, 82),
        control_event(1, 10, 42),
    ]
    bass_events = [
        program_event(2, instrument_program(conditions.instrumentation_hints, "bass")),
        control_event(2, 7, 96),
        control_event(2, 10, 32),
    ]
    drum_events: list[MidiEvent] = [control_event(DRUM_CHANNEL, 7, 92)]
    extra_tracks: dict[str, list[MidiEvent]] = {
        "rhythm_guitar": [program_event(3, 30), control_event(3, 7, 90), control_event(3, 10, 82)],
        "synth_hook": [program_event(4, 80), control_event(4, 7, 78), control_event(4, 10, 58)],
        "strings_pad": [program_event(5, 48), control_event(5, 7, 72), control_event(5, 10, 48)],
        "brass_stabs": [program_event(6, 61), control_event(6, 7, 88), control_event(6, 10, 72)],
        "piano_pulse": [program_event(7, 0), control_event(7, 7, 76), control_event(7, 10, 46)],
    }
    extra_note_counts = {name: 0 for name in extra_tracks}

    note_count = 0
    current_bar = 0
    motif_degrees = conditions.motif_degrees or (0, 2, 4, 3, 2, 5)
    motif_rhythm = conditions.motif_rhythm or (0.5,) * len(motif_degrees)
    arrangement_summary: list[dict[str, object]] = []
    for segment_idx, segment in enumerate(conditions.arc):
        segment_arousal = clamp(segment.arousal)
        energy = arousal_to_energy(segment_arousal)
        segment_active = active_instruments(segment, conditions.instrumentation_hints, energy)
        target_mora = (
            conditions.lyric_mora_counts[segment_idx]
            if segment_idx < len(conditions.lyric_mora_counts)
            else 0
        )
        arrangement_summary.append(
            {
                "label": segment.label,
                "active_instruments": sorted(segment_active),
                "rhythmic_density": segment.rhythmic_density,
                "harmonic_color": segment.harmonic_color,
                "motif_role": segment.motif_role,
            }
        )
        melody_velocity = int(38 + 62 * energy)
        chord_velocity = int(24 + 52 * energy)
        bass_velocity = int(34 + 58 * energy)

        for local_bar in range(segment.bars):
            absolute_bar = current_bar + local_bar
            start = bar_start(absolute_bar)
            chord = segment_chord(conditions, segment, absolute_bar)
            root = 48 + chord[0]

            if "harmony" in segment_active or "strings" in segment_active or "piano" in segment_active:
                if energy < 0.18:
                    chord_intervals = (chord[0],) if local_bar % 2 == 0 else ()
                elif energy < 0.48:
                    chord_intervals = (chord[0], chord[-1])
                else:
                    chord_intervals = chord
            else:
                chord_intervals = ()
            for interval in chord_intervals:
                chord_events.extend(note_events(1, 60 + interval, start, 4 * TICKS_PER_BEAT, chord_velocity))
                note_count += 1

            if "bass" not in segment_active:
                bass_beats = ()
            elif energy < 0.18:
                bass_beats = (0,) if local_bar % 2 == 0 else ()
            elif energy < 0.55:
                bass_beats = (0, 2)
            else:
                bass_beats = (0, 1, 2, 3)
            for beat in bass_beats:
                beat_tick = start + beat * TICKS_PER_BEAT
                bass_events.extend(
                    note_events(2, root - 12, beat_tick, TICKS_PER_BEAT // 2, bass_velocity)
                )
                note_count += 1

            motif_positions = motif_positions_for_bar(local_bar, segment, energy, motif_rhythm, target_mora)
            for pos in motif_positions:
                eighth_tick = start + pos * (TICKS_PER_BEAT // 2)
                motif_index = pos % len(motif_degrees)
                degree = motif_degrees[motif_index]
                role = segment.motif_role.lower()
                if "develop" in role and local_bar % 2 == 1:
                    degree += 1
                if ("thin" in role or "introduce" in role) and local_bar % 3 == 2:
                    degree += rng.randrange(0, 2)
                octave = 1 if ("hook" in role or energy > 0.72) and pos in (0, 3, 6) else 0
                base = 67 if "introduce" in role and energy < 0.45 else 72
                pitch = motif_pitch(scale, degree, base=base, octave=octave)
                dur = TICKS_PER_BEAT if energy < 0.35 else TICKS_PER_BEAT // 2
                lead_events.extend(note_events(0, pitch, eighth_tick, dur, melody_velocity))
                note_count += 1

            drums_active = "drums" in segment_active
            light_drums = any(item in segment.active_instruments for item in ("light drums", "percussion"))
            if drums_active and (light_percussion or light_drums or energy < 0.55) and energy >= 0.20:
                perc_beats = (1, 3) if energy >= 0.40 else (2,)
                for beat in perc_beats:
                    beat_tick = start + beat * TICKS_PER_BEAT
                    drum_pitch = 42 if light_percussion or light_drums else 36
                    drum_events.extend(note_events(DRUM_CHANNEL, drum_pitch, beat_tick, 40, 34 + int(18 * energy)))
                    note_count += 1
            elif drums_active and (heavy_drums or energy >= 0.55) and energy >= 0.25:
                drum_beats = range(BEATS_PER_BAR) if energy >= 0.78 else (0, 2)
                for beat in drum_beats:
                    beat_tick = start + beat * TICKS_PER_BEAT
                    drum_events.extend(note_events(DRUM_CHANNEL, 36, beat_tick, 60, 54 + int(38 * energy)))
                    note_count += 1
                    if energy >= 0.45 and beat in (1, 3):
                        drum_events.extend(note_events(DRUM_CHANNEL, 38, beat_tick, 60, 52 + int(40 * energy)))
                        note_count += 1
                    if energy >= 0.55:
                        drum_events.extend(note_events(DRUM_CHANNEL, 42, beat_tick, 40, 42 + int(24 * energy)))
                        note_count += 1
                    if energy > 0.82:
                        drum_events.extend(
                            note_events(
                                DRUM_CHANNEL,
                                46,
                                beat_tick + TICKS_PER_BEAT // 2,
                                40,
                                42 + int(30 * energy),
                            )
                        )
                        note_count += 1

            for track_name, events in extra_tracks.items():
                if track_name == "rhythm_guitar" and "guitar" in segment_active and energy >= 0.45:
                    guitar_velocity = int(48 + 42 * energy)
                    guitar_beats = (0, 2) if energy < 0.78 else (0, 1, 2, 3)
                    for beat in guitar_beats:
                        tick = start + beat * TICKS_PER_BEAT
                        for interval in (0, 7):
                            events.extend(note_events(3, root + interval, tick, TICKS_PER_BEAT // 2, guitar_velocity))
                            note_count += 1
                            extra_note_counts[track_name] += 1
                elif track_name == "synth_hook" and "synth" in segment_active and (energy >= 0.45 or "hook" in segment.motif_role):
                    synth_velocity = int(36 + 44 * energy)
                    synth_positions = (0, 2, 4, 6) if energy < 0.78 else tuple(range(BEATS_PER_BAR * 2))
                    for pos in synth_positions:
                        tick = start + pos * (TICKS_PER_BEAT // 2)
                        pitch = motif_pitch(scale, motif_degrees[pos % len(motif_degrees)], base=84)
                        events.extend(note_events(4, pitch, tick, TICKS_PER_BEAT // 2, synth_velocity))
                        note_count += 1
                        extra_note_counts[track_name] += 1
                elif track_name == "strings_pad" and "strings" in segment_active and energy < 0.72:
                    strings_velocity = int(24 + 38 * energy)
                    for interval in chord[:2]:
                        events.extend(note_events(5, 60 + interval, start, 4 * TICKS_PER_BEAT, strings_velocity))
                        note_count += 1
                        extra_note_counts[track_name] += 1
                elif track_name == "brass_stabs" and "brass" in segment_active and energy >= 0.62:
                    brass_velocity = int(46 + 46 * energy)
                    for beat in (0, 3) if energy < 0.85 else (0, 1, 2, 3):
                        tick = start + beat * TICKS_PER_BEAT
                        for interval in chord[-2:]:
                            events.extend(note_events(6, 72 + interval, tick, TICKS_PER_BEAT // 2, brass_velocity))
                            note_count += 1
                            extra_note_counts[track_name] += 1
                elif track_name == "piano_pulse" and "piano" in segment_active:
                    piano_velocity = int(28 + 42 * energy)
                    piano_beats = (0,) if energy < 0.35 else (0, 2)
                    for beat in piano_beats:
                        tick = start + beat * TICKS_PER_BEAT
                        for interval in chord[:2]:
                            events.extend(note_events(7, 60 + interval, tick, TICKS_PER_BEAT, piano_velocity))
                            note_count += 1
                            extra_note_counts[track_name] += 1

        current_bar += segment.bars

    final_root = root_pitch_for_bar(max(0, total_bars - 1), conditions)
    final_tick = max(0, total_ticks - TICKS_PER_BEAT)
    lead_events.extend(note_events(0, final_root + 36, final_tick, TICKS_PER_BEAT, 104))
    bass_events.extend(note_events(2, final_root - 12, final_tick, TICKS_PER_BEAT, 96))
    note_count += 2

    track_names = ["lead", "harmony", "bass", "drums"]
    tracks.extend(
        [
            make_track(lead_events, "lead"),
            make_track(chord_events, "harmony"),
            make_track(bass_events, "bass"),
            make_track(drum_events, "drums"),
        ]
    )
    for track_name, events in extra_tracks.items():
        if extra_note_counts[track_name] > 0:
            tracks.append(make_track(events, track_name))
            track_names.append(track_name)
    summary = MidiSummary(
        midi_path="",
        title=conditions.title,
        mode=conditions.mode,
        tempo_bpm=conditions.tempo_bpm,
        total_bars=total_bars,
        total_seconds=round(seconds, 3),
        tracks=tuple(track_names),
        note_count=note_count,
        motif_degrees=tuple(motif_degrees),
        arrangement=tuple(arrangement_summary),
    )
    return tracks, summary


def write_midi(tracks: tuple[bytes, ...] | list[bytes], out_path: Path) -> None:
    header = b"MThd" + struct.pack(">IHHH", 6, 1, len(tracks), TICKS_PER_BEAT)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(header + b"".join(tracks))


def validate_generation_conditions(conditions: GenerationConditions) -> None:
    if conditions.mode not in {"major", "minor", "ambiguous"}:
        raise ValueError("mode must be one of: major, minor, ambiguous")
    if not 40 <= conditions.tempo_bpm <= 220:
        raise ValueError("tempo_bpm must be between 40 and 220")
    if not conditions.arc:
        raise ValueError("arc must contain at least one segment")
    if len(conditions.motif_degrees) < 4:
        raise ValueError("motif_degrees must contain at least 4 scale degrees")


def generate_scaffold(conditions: GenerationConditions, out_path: str | Path) -> MidiSummary:
    tracks, summary = build_tracks(conditions)
    midi_path = Path(out_path)
    write_midi(tracks, midi_path)
    return MidiSummary(**{**asdict(summary), "midi_path": str(midi_path)})


def write_json_file(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=str) + "\n")


def dedupe_control_triples(controls: list[int]) -> list[int]:
    seen: set[tuple[int, int, int]] = set()
    deduped: list[tuple[int, int, int]] = []
    for triple in zip(controls[0::3], controls[1::3], controls[2::3]):
        if triple in seen:
            continue
        seen.add(triple)
        deduped.append(triple)
    deduped.sort(key=lambda item: item[0])
    return [token for triple in deduped for token in triple]


def condition_anchor_controls(
    all_events: list[int],
    conditions: GenerationConditions,
    generation_seconds: float,
    time_offset: int,
    note_offset: int,
    control_offset: int,
    time_resolution: int,
) -> list[int]:
    """Select hard musical anchors from the scaffold for AMT conditioning.

    AMT remains the model-backed generator, but the story controls should be
    real constraints rather than a tiny random hint. Sparse/low-energy segments
    keep only melodic/chord anchors, while high-energy segments keep the full
    arranged hook so the requested arc survives sampling.
    """

    segment_bars = [max(1, segment.bars) for segment in conditions.arc]
    total_bars = max(1, sum(segment_bars))
    segment_ends: list[float] = []
    running_bars = 0
    for bars in segment_bars:
        running_bars += bars
        segment_ends.append(generation_seconds * running_bars / total_bars)

    controls: list[int] = []
    for time_token, dur_token, note_token in zip(all_events[0::3], all_events[1::3], all_events[2::3]):
        event_seconds = max(0.0, (time_token - time_offset) / float(time_resolution))
        segment_idx = 0
        while segment_idx + 1 < len(segment_ends) and event_seconds >= segment_ends[segment_idx]:
            segment_idx += 1
        energy = arousal_to_energy(conditions.arc[segment_idx].arousal)
        note_value = note_token - note_offset
        instrument = note_value // 128
        pitch = note_value - 128 * instrument
        is_drum = instrument == 128
        is_melodic = not is_drum and pitch >= 48
        light_percussion = wants_light_percussion(conditions.instrumentation_hints)
        heavy_drums = wants_heavy_drums(conditions.instrumentation_hints)

        keep = False
        if energy < 0.18:
            keep = is_melodic and (pitch >= 60 or int(event_seconds * 2) % 4 == 0)
        elif energy < 0.48:
            if is_drum:
                keep = light_percussion and pitch == 42 and int(event_seconds * 2) % 4 == 0
            else:
                keep = is_melodic
        elif energy < 0.72:
            if is_drum:
                keep = (heavy_drums and pitch in {36, 38, 42}) or (light_percussion and pitch == 42)
            else:
                keep = is_melodic
        else:
            if is_drum and light_percussion and not heavy_drums:
                keep = pitch == 42
            else:
                keep = True

        if event_seconds < min(8.0, generation_seconds) and is_melodic and pitch >= 60:
            keep = True
        if keep:
            controls.extend([control_offset + time_token, control_offset + dur_token, control_offset + note_token])

    return controls


def add_tempo_to_mido(midi: object, tempo_bpm: int) -> None:
    import mido

    if not midi.tracks:
        midi.tracks.append(mido.MidiTrack())
    midi.tracks[0].insert(0, mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(tempo_bpm), time=0))


def load_amt_model(model_name: str, device: str) -> object:
    import torch
    from transformers import AutoModelForCausalLM

    cache_key = (model_name, device)
    if cache_key not in _AMT_MODEL_CACHE:
        kwargs: dict[str, object] = {
            "cache_dir": DEFAULT_HF_HOME,
        }
        if device == "cuda":
            kwargs["torch_dtype"] = torch.float16
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            **kwargs,
        ).to(device)
        model.eval()
        _AMT_MODEL_CACHE[cache_key] = model
    return _AMT_MODEL_CACHE[cache_key]


def generate_amt(
    conditions: GenerationConditions,
    out_path: str | Path,
    model_name: str = DEFAULT_AMT_MODEL,
    top_p: float = 0.96,
    max_seconds: float = 90.0,
) -> MidiSummary:
    """Generate MIDI with AMT, controlled by sparse scaffold events."""

    os.environ.setdefault("HF_HOME", DEFAULT_HF_HOME)
    os.environ.setdefault("HF_HUB_CACHE", f"{DEFAULT_HF_HOME}/hub")

    import numpy as np
    import torch
    from anticipation import ops
    from anticipation.config import TIME_RESOLUTION
    from anticipation.convert import events_to_midi, midi_to_events
    from anticipation.sample import generate as amt_generate
    from anticipation.tokenize import extract_random
    from anticipation.vocab import CONTROL_OFFSET, NOTE_OFFSET, TIME_OFFSET

    torch.manual_seed(conditions.seed)
    np.random.seed(conditions.seed)
    total_bars = sum(segment.bars for segment in conditions.arc)
    total_beats = total_bars * BEATS_PER_BAR
    total_seconds = total_beats * 60.0 / conditions.tempo_bpm
    # AMT converts seconds to ticks at 100 ticks/sec, then writes MIDI at
    # 50 ticks/beat. Generate by beat-count, not wall-clock tempo seconds.
    generation_seconds = max(8.0, min(total_beats / 2.0, max_seconds))

    with tempfile.TemporaryDirectory(prefix="aicomposer_amt_") as tmp:
        control_midi = Path(tmp) / "control_scaffold.mid"
        generate_scaffold(conditions, control_midi)
        all_events = midi_to_events(str(control_midi))
        _events, random_controls = extract_random(all_events, rate=5)
        anchor_controls = condition_anchor_controls(
            all_events=all_events,
            conditions=conditions,
            generation_seconds=generation_seconds,
            time_offset=TIME_OFFSET,
            note_offset=NOTE_OFFSET,
            control_offset=CONTROL_OFFSET,
            time_resolution=TIME_RESOLUTION,
        )
        controls = dedupe_control_triples(random_controls + anchor_controls)
        controls = ops.clip(controls, 0, generation_seconds, seconds=True)

        device = "cuda" if torch.cuda.is_available() else "cpu"
        model = load_amt_model(model_name, device)

        generated = amt_generate(
            model,
            start_time=0,
            end_time=generation_seconds,
            controls=controls,
            top_p=top_p,
        )
        completed = ops.combine(generated, controls) if controls else generated
        midi = events_to_midi(completed)
        add_tempo_to_mido(midi, conditions.tempo_bpm)
        midi_path = Path(out_path)
        midi_path.parent.mkdir(parents=True, exist_ok=True)
        midi.save(str(midi_path))

    return MidiSummary(
        midi_path=str(out_path),
        title=conditions.title,
        mode=conditions.mode,
        tempo_bpm=conditions.tempo_bpm,
        total_bars=total_bars,
        total_seconds=round(total_seconds, 3),
        tracks=("amt", "structured_condition_controls"),
        note_count=len(completed) // 3,
    )


def text2midi_config() -> dict[str, Any]:
    return {
        "repo_dir": Path(os.environ.get("AICOMPOSER_TEXT2MIDI_REPO", DEFAULT_TEXT2MIDI_REPO)),
        "candidates_per_segment": max(1, int(os.environ.get("AICOMPOSER_TEXT2MIDI_CANDIDATES", "2"))),
        "max_len": max(64, int(os.environ.get("AICOMPOSER_TEXT2MIDI_MAX_LEN", "256"))),
        "temperature": float(os.environ.get("AICOMPOSER_TEXT2MIDI_TEMPERATURE", "1.0")),
        "fp16": os.environ.get("AICOMPOSER_TEXT2MIDI_FP16", "1") != "0",
        "render_candidates": os.environ.get("AICOMPOSER_TEXT2MIDI_RENDER_CANDIDATES", "0") == "1",
    }


def load_text2midi_bundle(repo_dir: Path, fp16: bool) -> dict[str, Any]:
    cache_key = (str(repo_dir), fp16)
    if cache_key in _TEXT2MIDI_CACHE:
        return _TEXT2MIDI_CACHE[cache_key]
    if not repo_dir.exists():
        raise FileNotFoundError(
            f"Text2MIDI repo not found at {repo_dir}; run CORE-GEN Step 0 setup first or set AICOMPOSER_TEXT2MIDI_REPO"
        )

    os.environ.setdefault("HF_HOME", DEFAULT_HF_HOME)
    os.environ.setdefault("HF_HUB_CACHE", f"{DEFAULT_HF_HOME}/hub")
    if str(repo_dir) not in sys.path:
        sys.path.insert(0, str(repo_dir))

    import torch
    from huggingface_hub import hf_hub_download
    from transformers import T5Tokenizer

    from model.transformer_model import Transformer  # type: ignore

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_path = hf_hub_download("amaai-lab/text2midi", "pytorch_model.bin")
    tokenizer_path = hf_hub_download("amaai-lab/text2midi", "vocab_remi.pkl")
    with open(tokenizer_path, "rb") as handle:
        remi_tokenizer = pickle.load(handle)

    model = Transformer(len(remi_tokenizer), 768, 8, 2048, 18, 1024, False, 8, device=device)
    state = torch.load(model_path, map_location=device)
    model.load_state_dict(state)
    model.eval()
    if fp16 and device.type == "cuda":
        model.half()

    bundle = {
        "device": device,
        "model": model,
        "remi_tokenizer": remi_tokenizer,
        "text_tokenizer": T5Tokenizer.from_pretrained("google/flan-t5-base"),
        "fp16": fp16 and device.type == "cuda",
    }
    _TEXT2MIDI_CACHE[cache_key] = bundle
    return bundle


def density_phrase(density: str) -> str:
    if density == "sparse":
        return "sparse long notes with plenty of space"
    if density == "driving":
        return "driving eighth-note motion"
    if density == "eruption":
        return "dense sixteenth-note energy and strong accents"
    return "steady readable rhythm"


def segment_caption(conditions: GenerationConditions, segment: SegmentCondition, index: int, total: int) -> str:
    active = ", ".join(segment.active_instruments or ("lead", "harmony"))
    hints = ", ".join(conditions.instrumentation_hints)
    section_name = chr(ord("A") + index)
    return (
        f"Section {section_name} of an anime opening symbolic MIDI. "
        f"Write {segment.bars} bars in {conditions.mode} mode, 4/4 time, around {conditions.tempo_bpm} BPM. "
        f"Narrative role: {segment.label}; this is section {index + 1} of {total}. "
        f"Target energy/arousal is {segment.arousal:.2f}. "
        f"Use {active}; palette hints: {hints}. "
        f"Rhythm should be {density_phrase(segment.rhythmic_density)}. "
        f"Harmony color is {segment.harmonic_color}. "
        f"Motif role is {segment.motif_role}: keep a memorable lead hook or a clear variation. "
        f"Generate original symbolic music only, not any real song."
    )


def force_tempo_metadata(midi_path: Path, out_path: Path, conditions_tempo: int) -> None:
    import mido

    midi = mido.MidiFile(str(midi_path))
    if not midi.tracks:
        midi.tracks.append(mido.MidiTrack())
    midi.tracks[0].insert(0, mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(conditions_tempo), time=0))
    midi.save(str(out_path))


def text2midi_generate_one(
    caption: str,
    out_midi: Path,
    bundle: dict[str, Any],
    max_len: int,
    temperature: float,
    seed: int,
    tempo_bpm: int,
) -> dict[str, Any]:
    import torch
    import torch.nn as nn

    start = time.time()
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    tokenizer = bundle["text_tokenizer"]
    inputs = tokenizer(caption, return_tensors="pt", padding=True, truncation=True)
    input_ids = nn.utils.rnn.pad_sequence(inputs.input_ids, batch_first=True, padding_value=0).to(bundle["device"])
    attention_mask = nn.utils.rnn.pad_sequence(inputs.attention_mask, batch_first=True, padding_value=0).to(bundle["device"])

    with torch.no_grad():
        output = bundle["model"].generate(input_ids, attention_mask, max_len=max_len, temperature=temperature)
    generated_midi = bundle["remi_tokenizer"].decode(output[0].tolist())
    out_midi.parent.mkdir(parents=True, exist_ok=True)
    generated_midi.dump_midi(out_midi)
    force_tempo_metadata(out_midi, out_midi, tempo_bpm)
    return {
        "caption": caption,
        "midi": str(out_midi),
        "seed": seed,
        "max_len": max_len,
        "temperature": temperature,
        "device": str(bundle["device"]),
        "fp16_active": bool(bundle["fp16"]),
        "elapsed_sec": round(time.time() - start, 3),
    }


def score_text2midi_candidate(
    conditions: GenerationConditions,
    segment: SegmentCondition,
    midi_path: Path,
    wav_path: Path | None,
) -> dict[str, Any]:
    from dataclasses import asdict as dataclass_asdict

    from review.objective import ObjectivePlan, objective_score

    plan = ObjectivePlan(
        title=f"{conditions.title} / {segment.label}",
        mode=conditions.mode,
        tempo_min=max(40.0, conditions.tempo_bpm * 0.92),
        tempo_max=min(220.0, conditions.tempo_bpm * 1.08),
        arc=(segment.arousal,),
        instrumentation_hints=tuple(segment.active_instruments) + conditions.instrumentation_hints,
        segment_labels=(segment.label,),
        segment_bars=(segment.bars,),
    )
    return dataclass_asdict(objective_score(plan, midi_path, wav_path))


def maybe_render_candidate(midi_path: Path, wav_path: Path, enabled: bool) -> str | None:
    if not enabled:
        return None
    try:
        from dataclasses import asdict as dataclass_asdict

        from compose.render import DEFAULT_SOUNDFONT, render_midi

        summary = render_midi(midi_path=midi_path, wav_path=wav_path, soundfont_path=DEFAULT_SOUNDFONT)
        write_json_file(wav_path.with_suffix(".render.json"), dataclass_asdict(summary))
        return str(wav_path)
    except Exception as exc:  # pragma: no cover - evidence sidecar should not destroy generation
        write_json_file(wav_path.with_suffix(".render_error.json"), {"error": repr(exc)})
        return None


def adapt_msg_for_segment(msg: object, segment: SegmentCondition, tick: int, salt: int) -> object | None:
    """Apply code-level arrangement when the model cannot ingest exact dynamics."""

    msg_type = getattr(msg, "type", "")
    if msg_type != "note_on" or getattr(msg, "velocity", 0) <= 0:
        return msg

    energy = arousal_to_energy(segment.arousal)
    channel = int(getattr(msg, "channel", 0))
    rhythmic = segment.rhythmic_density
    if energy < 0.38 or rhythmic == "sparse":
        keep_fraction = 0.32
    elif energy < 0.72 or rhythmic == "steady":
        keep_fraction = 0.62
    else:
        keep_fraction = 1.0
    if channel == DRUM_CHANNEL and energy < 0.50:
        keep_fraction = min(keep_fraction, 0.18)

    bucket = ((tick // max(1, TICKS_PER_BEAT // 8)) * 37 + salt * 17) % 100
    if bucket >= int(keep_fraction * 100):
        return None

    velocity_scale = 0.45 + 0.55 * energy
    if rhythmic == "eruption":
        velocity_scale = max(velocity_scale, 0.95)
    next_velocity = max(12, min(127, int(round(getattr(msg, "velocity", 64) * velocity_scale))))
    return msg.copy(velocity=next_velocity, time=0)


def reserve_guided_lead_channel(msg: object) -> object:
    """Keep Text2MIDI material, but reserve channel 0 for the planned hook."""

    if hasattr(msg, "channel") and int(getattr(msg, "channel")) == 0:
        return msg.copy(channel=8, time=0)
    return msg.copy(time=0)


def distributed_note_starts(segment_ticks: int, count: int) -> tuple[int, ...]:
    if count <= 0:
        return ()
    grid = TICKS_PER_BEAT // 2
    usable_ticks = max(grid, segment_ticks - grid)
    starts: list[int] = []
    for idx in range(count):
        raw = idx * usable_ticks / max(1, count)
        quantized = int(round(raw / grid)) * grid
        quantized = min(max(0, quantized), max(0, segment_ticks - grid))
        if starts and quantized <= starts[-1]:
            quantized = min(max(0, segment_ticks - grid), starts[-1] + grid)
        starts.append(quantized)
    return tuple(starts)


def overlay_motif_degree(
    degree: int,
    segment: SegmentCondition,
    segment_idx: int,
    note_idx: int,
) -> int:
    role = segment.motif_role.lower()
    if "develop" in role and (note_idx // 2) % 2 == 1:
        return degree + 1
    if "hook" in role and note_idx % 8 in {6, 7}:
        return degree + 7
    if segment_idx == 0 and note_idx % 5 == 4:
        return degree - 1
    return degree


def add_guided_overlay_events(
    events: list[tuple[int, int, object]],
    conditions: GenerationConditions,
    start_order: int,
) -> tuple[int, int, dict[str, object]]:
    """Add code-realized controls the text backend cannot reliably obey.

    Text2MIDI still supplies the selected symbolic candidate material. This
    overlay is the planned OP guide melody/harmony: recurring motif, Japanese
    lyric-note density, and minor-mode anchors for the final stitched piece.
    """

    import mido

    order = start_order
    overlay_notes = 0
    scale = scale_for_mode(conditions.mode)
    motif_degrees = conditions.motif_degrees or (0, 2, 4, 3, 2, 5)
    total_target_mora = sum(max(0, value) for value in conditions.lyric_mora_counts)
    lead_program = instrument_program(conditions.instrumentation_hints, "lead")
    harmony_program = instrument_program(conditions.instrumentation_hints, "pad")
    bass_program = instrument_program(conditions.instrumentation_hints, "bass")
    for msg in (
        mido.Message("program_change", channel=0, program=lead_program, time=0),
        mido.Message("control_change", channel=0, control=7, value=102, time=0),
        mido.Message("control_change", channel=0, control=10, value=64, time=0),
        mido.Message("program_change", channel=1, program=harmony_program, time=0),
        mido.Message("control_change", channel=1, control=7, value=72, time=0),
        mido.Message("control_change", channel=1, control=10, value=42, time=0),
        mido.Message("program_change", channel=2, program=bass_program, time=0),
        mido.Message("control_change", channel=2, control=7, value=86, time=0),
        mido.Message("control_change", channel=2, control=10, value=30, time=0),
    ):
        events.append((0, order, msg))
        order += 1

    offset = 0
    segment_summaries: list[dict[str, object]] = []
    for segment_idx, segment in enumerate(conditions.arc):
        energy = arousal_to_energy(segment.arousal)
        segment_ticks = segment.bars * BEATS_PER_BAR * TICKS_PER_BEAT
        target_mora = (
            max(0, conditions.lyric_mora_counts[segment_idx])
            if segment_idx < len(conditions.lyric_mora_counts)
            else 0
        )
        if target_mora <= 0:
            if "sparse" in segment.rhythmic_density:
                target_mora = max(4, segment.bars * 2)
            elif "eruption" in segment.rhythmic_density or "hook" in segment.motif_role:
                target_mora = max(8, segment.bars * 4)
            else:
                target_mora = max(6, segment.bars * 3)
        starts = distributed_note_starts(segment_ticks, target_mora)
        segment_notes = 0
        for note_idx, local_start in enumerate(starts):
            degree = motif_degrees[note_idx % len(motif_degrees)]
            degree = overlay_motif_degree(degree, segment, segment_idx, note_idx)
            octave = 1 if ("hook" in segment.motif_role and note_idx % 5 in {0, 3}) else 0
            base = 67 if segment_idx == 0 else 72
            pitch = motif_pitch(scale, degree, base=base, octave=octave)
            next_start = starts[note_idx + 1] if note_idx + 1 < len(starts) else segment_ticks
            duration = max(TICKS_PER_BEAT // 3, min(TICKS_PER_BEAT, next_start - local_start - 12))
            velocity = max(42, min(112, int(48 + 56 * energy)))
            global_start = offset + local_start
            events.append((global_start, order, mido.Message("note_on", channel=0, note=pitch, velocity=velocity, time=0)))
            order += 1
            events.append((global_start + duration, order, mido.Message("note_off", channel=0, note=pitch, velocity=0, time=0)))
            order += 1
            overlay_notes += 1
            segment_notes += 1

        active = active_instruments(segment, conditions.instrumentation_hints, energy)
        for local_bar in range(segment.bars):
            absolute_bar = local_bar
            start = offset + local_bar * BEATS_PER_BAR * TICKS_PER_BEAT
            chord = chord_progression(conditions.mode, conditions.valence)[absolute_bar % len(chord_progression(conditions.mode, conditions.valence))]
            if "harmony" in active or "strings" in active or "synth" in active or energy >= 0.45:
                chord_tones = chord[:2] if energy < 0.55 else chord
                harmony_velocity = max(22, min(82, int(30 + 42 * energy)))
                for interval in chord_tones:
                    pitch = 60 + interval
                    events.append((start, order, mido.Message("note_on", channel=1, note=pitch, velocity=harmony_velocity, time=0)))
                    order += 1
                    events.append((start + BEATS_PER_BAR * TICKS_PER_BEAT, order, mido.Message("note_off", channel=1, note=pitch, velocity=0, time=0)))
                    order += 1
                    overlay_notes += 1
            if "bass" in active or energy >= 0.55:
                bass_velocity = max(34, min(96, int(38 + 46 * energy)))
                bass_beats = (0,) if energy < 0.45 else ((0, 2) if energy < 0.78 else (0, 1, 2, 3))
                for beat in bass_beats:
                    bass_start = start + beat * TICKS_PER_BEAT
                    pitch = 36 + chord[0]
                    events.append((bass_start, order, mido.Message("note_on", channel=2, note=pitch, velocity=bass_velocity, time=0)))
                    order += 1
                    events.append((bass_start + TICKS_PER_BEAT // 2, order, mido.Message("note_off", channel=2, note=pitch, velocity=0, time=0)))
                    order += 1
                    overlay_notes += 1

        segment_summaries.append(
            {
                "label": segment.label,
                "lead_notes": segment_notes,
                "target_mora": target_mora,
                "active_instruments": sorted(active),
            }
        )
        offset += segment_ticks

    return overlay_notes, order, {
        "enabled": True,
        "lead_channel": 0,
        "model_channel_0_remapped_to": 8,
        "motif_degrees": tuple(motif_degrees),
        "total_target_mora": total_target_mora,
        "segments": segment_summaries,
    }


def merge_midi_sections(selected_paths: list[Path], conditions: GenerationConditions, out_path: Path) -> int:
    import mido

    out_ticks_per_beat = TICKS_PER_BEAT
    events: list[tuple[int, int, object]] = []
    order = 0
    offset = 0
    for segment, midi_path in zip(conditions.arc, selected_paths):
        midi = mido.MidiFile(str(midi_path))
        scale = out_ticks_per_beat / max(1, midi.ticks_per_beat)
        local_events: list[tuple[int, object]] = []
        local_max_tick = 0
        for track in midi.tracks:
            abs_tick = 0
            for msg in track:
                abs_tick += msg.time
                if msg.type == "end_of_track" or msg.is_meta:
                    continue
                local_tick = int(round(abs_tick * scale))
                local_events.append((local_tick, msg.copy(time=0)))
                local_max_tick = max(local_max_tick, local_tick)

        segment_ticks = segment.bars * BEATS_PER_BAR * out_ticks_per_beat
        source_ticks = max(out_ticks_per_beat, local_max_tick + out_ticks_per_beat)
        if not local_events:
            offset += segment_ticks
            continue
        repeat_start = 0
        while repeat_start < segment_ticks:
            for local_tick, msg in local_events:
                stitched_tick = repeat_start + local_tick
                if stitched_tick >= segment_ticks:
                    continue
                model_msg = reserve_guided_lead_channel(msg)
                adapted = adapt_msg_for_segment(model_msg, segment, stitched_tick, order)
                if adapted is None:
                    continue
                events.append((offset + stitched_tick, order, adapted.copy(time=0)))
                order += 1
            repeat_start += source_ticks
        offset += segment_ticks

    overlay_note_count, order, overlay_summary = add_guided_overlay_events(events, conditions, order)

    track = mido.MidiTrack()
    title = conditions.title.encode("ascii", errors="ignore")[:64].decode("ascii", errors="ignore")
    track.append(mido.MetaMessage("track_name", name=title or "text2midi_gacha", time=0))
    track.append(mido.MetaMessage("time_signature", numerator=4, denominator=4, time=0))
    track.append(mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(conditions.tempo_bpm), time=0))
    last_tick = 0
    note_count = 0
    for tick, _order, msg in sorted(events, key=lambda item: (item[0], item[1])):
        msg.time = max(0, tick - last_tick)
        if msg.type == "note_on" and getattr(msg, "velocity", 0) > 0:
            note_count += 1
        track.append(msg)
        last_tick = tick
    track.append(mido.MetaMessage("end_of_track", time=out_ticks_per_beat))
    merged = mido.MidiFile(type=1, ticks_per_beat=out_ticks_per_beat)
    merged.tracks.append(track)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    merged.save(str(out_path))
    setattr(merge_midi_sections, "last_overlay_summary", overlay_summary)
    return note_count + overlay_note_count


def generate_text2midi(conditions: GenerationConditions, out_path: str | Path) -> MidiSummary:
    """Generate section-wise Text2MIDI gacha and stitch selected candidates."""

    cfg = text2midi_config()
    bundle = load_text2midi_bundle(cfg["repo_dir"], cfg["fp16"])
    midi_path = Path(out_path)
    candidate_root = midi_path.parent / f"{midi_path.stem}_text2midi_candidates"
    selected_paths: list[Path] = []
    selector_summary: list[dict[str, Any]] = []

    total_segments = len(conditions.arc)
    for segment_idx, segment in enumerate(conditions.arc):
        segment_dir = candidate_root / f"segment_{segment_idx:02d}_{segment.label}"
        segment_dir.mkdir(parents=True, exist_ok=True)
        caption = segment_caption(conditions, segment, segment_idx, total_segments)
        write_json_file(segment_dir / "input_caption.json", {"caption": caption, "segment": asdict(segment)})
        candidates: list[dict[str, Any]] = []
        for candidate_idx in range(cfg["candidates_per_segment"]):
            candidate_seed = conditions.seed + 1000 * segment_idx + candidate_idx
            candidate_midi = segment_dir / f"candidate_{candidate_idx:02d}.mid"
            summary = text2midi_generate_one(
                caption=caption,
                out_midi=candidate_midi,
                bundle=bundle,
                max_len=cfg["max_len"],
                temperature=cfg["temperature"],
                seed=candidate_seed,
                tempo_bpm=conditions.tempo_bpm,
            )
            wav_path = candidate_midi.with_suffix(".wav")
            rendered_wav = maybe_render_candidate(candidate_midi, wav_path, cfg["render_candidates"])
            objective = score_text2midi_candidate(
                conditions=conditions,
                segment=segment,
                midi_path=candidate_midi,
                wav_path=Path(rendered_wav) if rendered_wav else None,
            )
            payload = {
                **summary,
                "wav": rendered_wav,
                "objective": objective,
                "objective_score": objective["objective_score"],
                "sub_scores": objective["sub_scores"],
            }
            write_json_file(segment_dir / f"candidate_{candidate_idx:02d}_summary.json", payload)
            candidates.append(payload)
        selected = max(candidates, key=lambda item: item["objective_score"])
        selected_idx = candidates.index(selected)
        selected_paths.append(Path(selected["midi"]))
        selection = {
            "segment_index": segment_idx,
            "segment_label": segment.label,
            "caption": caption,
            "selected_candidate": selected_idx,
            "selected_midi": selected["midi"],
            "selected_wav": selected.get("wav"),
            "selected_objective_score": selected["objective_score"],
            "candidates": candidates,
        }
        write_json_file(segment_dir / "selected_candidate.json", selection)
        selector_summary.append(selection)

    note_count = merge_midi_sections(selected_paths, conditions, midi_path)
    overlay_summary = getattr(merge_midi_sections, "last_overlay_summary", {})
    total_bars = sum(segment.bars for segment in conditions.arc)
    total_seconds = total_bars * BEATS_PER_BAR * 60.0 / conditions.tempo_bpm
    write_json_file(
        candidate_root / "selector_summary.json",
        {
            "backend": "text2midi",
            "candidate_root": str(candidate_root),
            "output_midi": str(midi_path),
            "config": {**cfg, "repo_dir": str(cfg["repo_dir"])},
            "segments": selector_summary,
        },
    )
    return MidiSummary(
        midi_path=str(midi_path),
        title=conditions.title,
        mode=conditions.mode,
        tempo_bpm=conditions.tempo_bpm,
        total_bars=total_bars,
        total_seconds=round(total_seconds, 3),
        tracks=("text2midi_gacha", "reviewer_selected_sections"),
        note_count=note_count,
        motif_degrees=conditions.motif_degrees,
        arrangement=(
            {
                "candidate_root": str(candidate_root),
                "selector_summary": str(candidate_root / "selector_summary.json"),
                "segments": [
                    {
                        "label": item["segment_label"],
                        "selected_candidate": item["selected_candidate"],
                        "selected_objective_score": item["selected_objective_score"],
                        "candidate_count": len(item["candidates"]),
                    }
                    for item in selector_summary
                ],
                "guided_overlay": overlay_summary,
            },
        ),
    )


def generate(
    conditions: Any,
    out_path: str | Path,
    backend: str | None = None,
) -> Any:
    """Generate a conditioned artifact behind the current backend seam.

    Symbolic backends return `MidiSummary`; the live ACE-Step backend returns
    `AudioSummary` with WAV paths.
    """

    selected = backend or os.environ.get("AICOMPOSER_GENERATOR_BACKEND", "scaffold")
    if selected in {"acestep", "ace", "audio"}:
        from compose.acestep_audio import generate_acestep

        return generate_acestep(conditions, out_path)

    validate_generation_conditions(conditions)
    if selected == "scaffold":
        return generate_scaffold(conditions, out_path)
    if selected == "amt":
        return generate_amt(conditions, out_path)
    if selected == "text2midi":
        return generate_text2midi(conditions, out_path)
    if selected == "songcomposer":
        repo_root = Path(__file__).resolve().parents[1]
        if str(repo_root) not in sys.path:
            sys.path.insert(0, str(repo_root))
        from compose.songcomposer import generate_songcomposer

        return generate_songcomposer(conditions, out_path)
    raise ValueError("backend must be one of: scaffold, amt, text2midi, songcomposer, acestep")


def preset_conditions(name: str, seed: int) -> GenerationConditions:
    presets = {
        "battle": GenerationConditions(
            title="Steel Roar Generator Smoke",
            mode="minor",
            tempo_bpm=156,
            valence=-0.15,
            arousal=0.85,
            arc=(
                SegmentCondition("oppressed_intro", 4, 0.25),
                SegmentCondition("defiant_rise", 4, 0.55),
                SegmentCondition("chorus_climax", 8, 0.95),
            ),
            instrumentation_hints=("brass", "distorted guitar", "drums", "bass"),
            seed=seed,
        ),
        "healing": GenerationConditions(
            title="Sunlit Cat Generator Smoke",
            mode="major",
            tempo_bpm=88,
            valence=0.8,
            arousal=-0.35,
            arc=(
                SegmentCondition("warm_intro", 4, 0.10),
                SegmentCondition("soft_swell", 4, 0.30),
                SegmentCondition("gentle_close", 4, 0.15),
            ),
            instrumentation_hints=("piano", "strings", "acoustic"),
            seed=seed,
        ),
    }
    try:
        return presets[name]
    except KeyError as exc:
        raise ValueError(f"unknown preset {name!r}; choose from {sorted(presets)}") from exc


def load_conditions(path: Path, seed: int | None = None) -> GenerationConditions:
    raw = json.loads(path.read_text())
    arc = tuple(
        SegmentCondition(
            label=str(item["label"]),
            bars=int(item["bars"]),
            arousal=float(item["arousal"]),
            active_instruments=tuple(item.get("active_instruments", ())),
            rhythmic_density=str(item.get("rhythmic_density", "steady")),
            harmonic_color=str(item.get("harmonic_color", "neutral")),
            motif_role=str(item.get("motif_role", "develop")),
        )
        for item in raw["arc"]
    )
    data = {
        "title": raw["title"],
        "mode": raw["mode"],
        "tempo_bpm": int(raw["tempo_bpm"]),
        "valence": float(raw["valence"]),
        "arousal": float(raw["arousal"]),
        "arc": arc,
        "instrumentation_hints": tuple(raw.get("instrumentation_hints", ())),
        "seed": int(raw.get("seed", 0) if seed is None else seed),
        "lyric_mora_counts": tuple(int(value) for value in raw.get("lyric_mora_counts", ())),
        "motif_degrees": tuple(int(value) for value in raw.get("motif_degrees", (0, 2, 4, 3, 2, 5))),
        "motif_rhythm": tuple(float(value) for value in raw.get("motif_rhythm", (0.5, 0.5, 0.5, 0.5, 0.5, 0.5))),
    }
    return GenerationConditions(**data)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate a conditioned MIDI smoke-test file.")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--preset", choices=["battle", "healing"])
    source.add_argument("--conditions-json", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--summary-json", type=Path)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--backend", choices=["scaffold", "amt", "text2midi", "songcomposer", "acestep"], default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.preset:
        conditions = preset_conditions(args.preset, args.seed)
    else:
        conditions = load_conditions(args.conditions_json, args.seed)

    summary = generate(conditions, args.out, backend=args.backend)
    print(json.dumps(asdict(summary), indent=2))
    if args.summary_json:
        args.summary_json.parent.mkdir(parents=True, exist_ok=True)
        args.summary_json.write_text(json.dumps(asdict(summary), indent=2) + "\n")


if __name__ == "__main__":
    main()
