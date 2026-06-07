"""Deterministic objective reviewer for generated MIDI/audio.

No LLM calls are allowed here. Given the same plan, MIDI, and optional WAV, this
module returns the same score and feature breakdown.
"""

from __future__ import annotations

import argparse
import array
import json
import math
import struct
import wave
from dataclasses import asdict, dataclass
from pathlib import Path
from collections import Counter
from statistics import mean
from typing import Any

from compose.lyrics import (
    LyricLine,
    count_mora,
    count_similarity,
    lyric_prosody_score,
    lyric_rhyme_score,
)
from review.lyric_alignment import score_text_alignment


TICKS_PER_BEAT_DEFAULT = 480
DRUM_CHANNEL = 9
NOTE_NAMES = ("C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B")
MAJOR_SCALE = {0, 2, 4, 5, 7, 9, 11}
MINOR_SCALE = {0, 2, 3, 5, 7, 8, 10}
MAJOR_PROFILE = (6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88)
MINOR_PROFILE = (6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17)


@dataclass(frozen=True)
class ObjectivePlan:
    mode: str
    tempo_min: float
    tempo_max: float
    arc: tuple[float, ...]
    instrumentation_hints: tuple[str, ...]
    title: str = ""
    segment_labels: tuple[str, ...] = ()
    segment_bars: tuple[int, ...] = ()
    lyrics: tuple[LyricLine, ...] = ()


@dataclass(frozen=True)
class MidiNote:
    channel: int
    pitch: int
    start_tick: int
    end_tick: int
    velocity: int


@dataclass(frozen=True)
class MidiFeatures:
    ticks_per_beat: int
    tempo_bpm: float
    total_ticks: int
    total_beats: float
    total_seconds: float
    note_count: int
    melodic_note_count: int
    drum_note_count: int
    detected_key: str
    detected_mode: str
    key_confidence: float
    pitch_in_scale_rate: float
    rhythmic_grid_rate: float
    program_numbers: tuple[int, ...]
    segment_arousal: tuple[float, ...]
    segment_note_density: tuple[float, ...]
    segment_velocity: tuple[float, ...]
    segment_rms: tuple[float, ...]


@dataclass(frozen=True)
class ObjectiveResult:
    objective_score: float
    passed: bool
    threshold: float
    sub_scores: dict[str, float]
    features: MidiFeatures
    plan: ObjectivePlan
    breakdown: tuple[str, ...]


@dataclass(frozen=True)
class AudioFeatures:
    sample_rate: int
    duration_sec: float
    tempo_bpm: float
    beat_count: int
    detected_key: str
    detected_mode: str
    key_clarity: float
    brightness: float
    mean_rms: float
    mean_onset_strength: float
    peak_abs: float
    clipping_ratio: float
    silence_ratio: float
    segment_labels: tuple[str, ...]
    segment_rms: tuple[float, ...]
    segment_onset: tuple[float, ...]
    chorus_index: int
    chorus_is_peak: bool
    repeated_sections: tuple[tuple[int, int, float], ...]


@dataclass(frozen=True)
class AudioObjectiveResult:
    objective: dict[str, Any]
    subjective: dict[str, Any]
    decision: dict[str, Any]
    features: AudioFeatures
    plan: ObjectivePlan
    breakdown: tuple[str, ...]


def read_vlq(data: bytes, index: int) -> tuple[int, int]:
    value = 0
    while True:
        byte = data[index]
        index += 1
        value = (value << 7) | (byte & 0x7F)
        if byte < 0x80:
            return value, index


def channel_data_len(status: int) -> int:
    kind = status & 0xF0
    if kind in (0xC0, 0xD0):
        return 1
    if 0x80 <= kind <= 0xE0:
        return 2
    raise ValueError(f"unsupported MIDI status byte: 0x{status:02x}")


def parse_track(track_data: bytes) -> tuple[list[MidiNote], list[int], list[int]]:
    tick = 0
    index = 0
    running_status: int | None = None
    active: dict[tuple[int, int], list[tuple[int, int]]] = {}
    notes: list[MidiNote] = []
    tempos: list[int] = []
    programs: list[int] = []

    while index < len(track_data):
        delta, index = read_vlq(track_data, index)
        tick += delta
        status = track_data[index]

        if status == 0xFF:
            index += 1
            meta_type = track_data[index]
            index += 1
            length, index = read_vlq(track_data, index)
            payload = track_data[index : index + length]
            index += length
            if meta_type == 0x51 and length == 3:
                tempos.append(int.from_bytes(payload, "big"))
            continue

        if status in (0xF0, 0xF7):
            index += 1
            length, index = read_vlq(track_data, index)
            index += length
            continue

        if status >= 0x80:
            index += 1
            running_status = status
            first_data = None
        else:
            if running_status is None:
                raise ValueError("running status encountered before a status byte")
            first_data = status
            status = running_status
            index += 1

        data_len = channel_data_len(status)
        if first_data is None:
            payload = track_data[index : index + data_len]
            index += data_len
        else:
            payload = bytes([first_data]) + track_data[index : index + data_len - 1]
            index += data_len - 1

        kind = status & 0xF0
        channel = status & 0x0F
        if kind == 0xC0:
            programs.append(payload[0])
        elif kind in (0x80, 0x90):
            pitch = payload[0]
            velocity = payload[1]
            key = (channel, pitch)
            if kind == 0x90 and velocity > 0:
                active.setdefault(key, []).append((tick, velocity))
            elif key in active and active[key]:
                start_tick, start_velocity = active[key].pop(0)
                if tick > start_tick:
                    notes.append(MidiNote(channel, pitch, start_tick, tick, start_velocity))

    return notes, tempos, programs


def parse_midi(midi_path: Path) -> tuple[int, list[MidiNote], list[int], list[int]]:
    data = midi_path.read_bytes()
    if data[:4] != b"MThd":
        raise ValueError(f"not a MIDI file: {midi_path}")
    header_len, _fmt, track_count, division = struct.unpack(">IHHH", data[4:14])
    if division & 0x8000:
        raise ValueError("SMPTE time-division MIDI is not supported")

    index = 8 + header_len
    notes: list[MidiNote] = []
    tempos: list[int] = []
    programs: list[int] = []
    for _ in range(track_count):
        if data[index : index + 4] != b"MTrk":
            raise ValueError("expected MTrk chunk")
        length = struct.unpack(">I", data[index + 4 : index + 8])[0]
        index += 8
        track_notes, track_tempos, track_programs = parse_track(data[index : index + length])
        notes.extend(track_notes)
        tempos.extend(track_tempos)
        programs.extend(track_programs)
        index += length
    return division, notes, tempos, programs


def pearson(a: tuple[float, ...], b: tuple[float, ...]) -> float:
    ma = mean(a)
    mb = mean(b)
    va = sum((x - ma) ** 2 for x in a)
    vb = sum((x - mb) ** 2 for x in b)
    if va == 0 or vb == 0:
        return 0.0
    return sum((x - ma) * (y - mb) for x, y in zip(a, b)) / math.sqrt(va * vb)


def detect_key_mode(notes: list[MidiNote]) -> tuple[str, str, float, tuple[float, ...]]:
    histogram = [0.0] * 12
    for note in notes:
        if note.channel == DRUM_CHANNEL:
            continue
        weight = max(1, note.end_tick - note.start_tick) * note.velocity
        histogram[note.pitch % 12] += weight
    if sum(histogram) == 0:
        return "C", "ambiguous", 0.0, tuple(histogram)

    hist = tuple(histogram)
    best_key = 0
    best_mode = "major"
    best_score = -2.0
    second_score = -2.0
    for tonic in range(12):
        rotated_major = tuple(MAJOR_PROFILE[(pc - tonic) % 12] for pc in range(12))
        rotated_minor = tuple(MINOR_PROFILE[(pc - tonic) % 12] for pc in range(12))
        for mode, profile in (("major", rotated_major), ("minor", rotated_minor)):
            score = pearson(hist, profile)
            if score > best_score:
                second_score = best_score
                best_score = score
                best_key = tonic
                best_mode = mode
            elif score > second_score:
                second_score = score

    confidence = max(0.0, min(1.0, (best_score - second_score + 1.0) / 2.0))
    return NOTE_NAMES[best_key], best_mode, round(confidence, 3), hist


def pitch_in_scale_rate(notes: list[MidiNote], key_name: str, mode: str) -> float:
    if mode not in {"major", "minor"}:
        return 0.0
    tonic = NOTE_NAMES.index(key_name)
    scale = MAJOR_SCALE if mode == "major" else MINOR_SCALE
    melodic = [note for note in notes if note.channel != DRUM_CHANNEL]
    if not melodic:
        return 0.0
    in_scale = sum(1 for note in melodic if (note.pitch - tonic) % 12 in scale)
    return round(in_scale / len(melodic), 3)


def rhythmic_grid_rate(notes: list[MidiNote], ticks_per_beat: int) -> float:
    if not notes:
        return 0.0
    grid = ticks_per_beat // 4
    tolerance = max(6, ticks_per_beat // 32)
    aligned = 0
    for note in notes:
        remainder = note.start_tick % grid
        if min(remainder, grid - remainder) <= tolerance:
            aligned += 1
    return round(aligned / len(notes), 3)


def read_wav_segment_rms(wav_path: Path | None, segments: int) -> tuple[float, ...]:
    if wav_path is None or not wav_path.exists() or segments <= 0:
        return tuple(0.5 for _ in range(max(segments, 1)))

    with wave.open(str(wav_path), "rb") as handle:
        channels = handle.getnchannels()
        sample_width = handle.getsampwidth()
        frames = handle.getnframes()
        raw = handle.readframes(frames)

    if sample_width != 2 or frames == 0:
        return tuple(0.5 for _ in range(segments))

    samples = array.array("h")
    samples.frombytes(raw)
    if struct.pack("=h", 1) != struct.pack("<h", 1):
        samples.byteswap()

    mono: list[float] = []
    for idx in range(0, len(samples), channels):
        mono.append(sum(samples[idx : idx + channels]) / channels / 32768.0)

    values = []
    for segment_idx in range(segments):
        start = int(segment_idx * len(mono) / segments)
        end = int((segment_idx + 1) * len(mono) / segments)
        chunk = mono[start:end]
        if not chunk:
            values.append(0.0)
        else:
            values.append(math.sqrt(sum(sample * sample for sample in chunk) / len(chunk)))

    max_value = max(values) if values else 0.0
    if max_value <= 0:
        return tuple(0.0 for _ in values)
    return tuple(round(value / max_value, 3) for value in values)


def segment_features(
    notes: list[MidiNote],
    total_ticks: int,
    ticks_per_beat: int,
    segments: int,
    segment_rms: tuple[float, ...],
) -> tuple[tuple[float, ...], tuple[float, ...], tuple[float, ...]]:
    densities = []
    velocities = []
    arousal = []
    for segment_idx in range(segments):
        start = int(segment_idx * total_ticks / segments)
        end = int((segment_idx + 1) * total_ticks / segments)
        segment_notes = [note for note in notes if start <= note.start_tick < end]
        duration_beats = max((end - start) / ticks_per_beat, 1e-6)
        onset_per_beat = len(segment_notes) / duration_beats
        drum_per_beat = sum(1 for note in segment_notes if note.channel == DRUM_CHANNEL) / duration_beats
        avg_velocity = mean([note.velocity for note in segment_notes]) / 127.0 if segment_notes else 0.0
        density_norm = min(1.0, onset_per_beat / 5.0)
        drum_norm = min(1.0, drum_per_beat / 3.0)
        rms_norm = segment_rms[segment_idx] if segment_idx < len(segment_rms) else 0.5
        energy_01 = 0.45 * density_norm + 0.25 * avg_velocity + 0.20 * drum_norm + 0.10 * rms_norm
        densities.append(round(onset_per_beat, 3))
        velocities.append(round(avg_velocity, 3))
        arousal.append(round(2.0 * energy_01 - 1.0, 3))
    return tuple(arousal), tuple(densities), tuple(velocities)


def extract_features(midi_path: Path, wav_path: Path | None, segments: int) -> MidiFeatures:
    ticks_per_beat, notes, tempos_us, programs = parse_midi(midi_path)
    tempo_us = tempos_us[0] if tempos_us else 500_000
    tempo_bpm = 60_000_000 / tempo_us
    total_ticks = max((note.end_tick for note in notes), default=ticks_per_beat)
    total_beats = total_ticks / ticks_per_beat
    total_seconds = total_beats * 60.0 / tempo_bpm
    melodic = [note for note in notes if note.channel != DRUM_CHANNEL]
    drums = [note for note in notes if note.channel == DRUM_CHANNEL]
    key, mode, confidence, _histogram = detect_key_mode(notes)
    segment_rms = read_wav_segment_rms(wav_path, segments)
    segment_arousal, segment_density, segment_velocity = segment_features(
        notes,
        total_ticks,
        ticks_per_beat,
        segments,
        segment_rms,
    )
    return MidiFeatures(
        ticks_per_beat=ticks_per_beat,
        tempo_bpm=round(tempo_bpm, 3),
        total_ticks=total_ticks,
        total_beats=round(total_beats, 3),
        total_seconds=round(total_seconds, 3),
        note_count=len(notes),
        melodic_note_count=len(melodic),
        drum_note_count=len(drums),
        detected_key=key,
        detected_mode=mode,
        key_confidence=confidence,
        pitch_in_scale_rate=pitch_in_scale_rate(notes, key, mode),
        rhythmic_grid_rate=rhythmic_grid_rate(notes, ticks_per_beat),
        program_numbers=tuple(sorted(set(programs))),
        segment_arousal=segment_arousal,
        segment_note_density=segment_density,
        segment_velocity=segment_velocity,
        segment_rms=segment_rms,
    )


def score_tempo(tempo: float, plan: ObjectivePlan) -> float:
    if plan.tempo_min <= tempo <= plan.tempo_max:
        return 1.0
    center = (plan.tempo_min + plan.tempo_max) / 2.0
    tolerance = max(12.0, center * 0.35)
    distance = plan.tempo_min - tempo if tempo < plan.tempo_min else tempo - plan.tempo_max
    return round(max(0.0, 1.0 - distance / tolerance), 3)


def score_mode(features: MidiFeatures, plan: ObjectivePlan) -> float:
    if plan.mode == "ambiguous":
        return 0.45 if features.detected_mode in {"major", "minor", "ambiguous"} else 0.0
    if features.detected_mode == plan.mode:
        return round(max(0.0, min(1.0, features.key_confidence)), 3)
    return 0.20 if features.key_confidence < 0.58 else 0.0


def direction(value: float, threshold: float) -> int:
    if value > threshold:
        return 1
    if value < -threshold:
        return -1
    return 0


def plan_arc_to_unit(arc: tuple[float, ...]) -> tuple[float, ...]:
    """Convert plan arousal to 0..1, accepting both legacy -1..1 and plan JSON 0..1."""
    if not arc:
        return ()
    if min(arc) >= 0.0 and max(arc) <= 1.0:
        return tuple(max(0.0, min(1.0, value)) for value in arc)
    return tuple(max(0.0, min(1.0, (value + 1.0) / 2.0)) for value in arc)


def realized_arc_to_unit(arc: tuple[float, ...]) -> tuple[float, ...]:
    return tuple(max(0.0, min(1.0, (value + 1.0) / 2.0)) for value in arc)


def score_narrative_arc(features: MidiFeatures, plan: ObjectivePlan) -> float:
    target = plan_arc_to_unit(plan.arc)
    realized = realized_arc_to_unit(features.segment_arousal)
    if not target or len(target) != len(realized):
        return 0.0

    mae = mean(abs(a - b) for a, b in zip(target, realized))
    level_score = max(0.0, 1.0 - mae / 0.65)
    comparisons = 0
    matches = 0
    for left, right in zip(range(len(target) - 1), range(1, len(target))):
        target_delta = target[right] - target[left]
        target_dir = direction(target_delta, 0.04)
        if target_dir == 0:
            continue
        realized_delta = realized[right] - realized[left]
        realized_threshold = max(0.06, abs(target_delta) * 0.30)
        realized_dir = direction(realized_delta, realized_threshold)
        comparisons += 1
        if realized_dir == target_dir:
            matches += 1
    trend_score = matches / comparisons if comparisons else 1.0

    corr = pearson(target, realized)
    corr_score = (corr + 1.0) / 2.0
    raw = 0.70 * trend_score + 0.20 * corr_score + 0.10 * level_score
    target_range = max(target) - min(target)
    realized_range = max(realized) - min(realized)
    if target_range >= 0.18:
        range_ratio = min(1.0, realized_range / max(target_range * 0.75, 1e-6))
        raw *= 0.35 + 0.65 * range_ratio
    return round(max(0.0, min(1.0, raw)), 3)


def score_arc(features: MidiFeatures, plan: ObjectivePlan) -> float:
    return score_narrative_arc(features, plan)


def score_energy_level(features: MidiFeatures, plan: ObjectivePlan) -> float:
    target = plan_arc_to_unit(plan.arc)
    realized = realized_arc_to_unit(features.segment_arousal)
    if not target or not realized:
        return 0.0
    diff = abs(mean(target) - mean(realized))
    return round(max(0.0, 1.0 - diff / 0.65), 3)


def score_emotional_congruence(features: MidiFeatures, plan: ObjectivePlan) -> float:
    mode = score_mode(features, plan)
    tempo = score_tempo(features.tempo_bpm, plan)
    energy = score_energy_level(features, plan)
    return round(0.45 * mode + 0.35 * tempo + 0.20 * energy, 3)


def program_family(program: int) -> set[str]:
    if 0 <= program <= 7:
        return {"piano"}
    if 24 <= program <= 31:
        return {"guitar", "distorted guitar", "acoustic"}
    if 32 <= program <= 39:
        return {"bass"}
    if 40 <= program <= 51:
        return {"strings"}
    if 56 <= program <= 63:
        return {"brass"}
    if 80 <= program <= 103:
        return {"synth"}
    return set()


def score_instrumentation(features: MidiFeatures, plan: ObjectivePlan) -> float:
    ignored_tokens = ("a-cappella", "acappella", "vocal", "voice", "voices", "choir", "breath", "echo")
    hints = [
        hint.lower()
        for hint in plan.instrumentation_hints
        if not any(token in hint.lower() for token in ignored_tokens)
    ]
    if not hints:
        return 1.0
    present: set[str] = set()
    for program in features.program_numbers:
        present |= program_family(program)
    if features.drum_note_count > 0:
        present.add("drums")

    matched = 0
    for hint in hints:
        if any(token in present for token in (hint, *hint.split())):
            matched += 1
        elif "guitar" in hint and "guitar" in present:
            matched += 1
    return round(matched / len(hints), 3)


def score_sanity(features: MidiFeatures) -> float:
    density_ok = 1.0 if features.note_count >= 32 and features.total_seconds >= 5.0 else 0.35
    scale_ok = features.pitch_in_scale_rate
    rhythm_ok = features.rhythmic_grid_rate
    return round(0.35 * density_ok + 0.35 * scale_ok + 0.30 * rhythm_ok, 3)


def melody_stream(notes: list[MidiNote]) -> tuple[MidiNote, ...]:
    groups: dict[int, list[MidiNote]] = {}
    for note in notes:
        if note.channel == DRUM_CHANNEL:
            continue
        groups.setdefault(note.channel, []).append(note)
    if not groups:
        return ()

    def channel_score(items: list[MidiNote]) -> float:
        avg_pitch = mean(note.pitch for note in items)
        return len(items) + max(0.0, avg_pitch - 54.0) * 0.20

    if len(groups.get(0, ())) >= 4:
        selected = groups[0]
    else:
        selected = max(groups.values(), key=channel_score)

    by_start: dict[int, MidiNote] = {}
    for note in selected:
        current = by_start.get(note.start_tick)
        if current is None or note.pitch > current.pitch:
            by_start[note.start_tick] = note
    return tuple(by_start[tick] for tick in sorted(by_start))


def motif_windows(melody: tuple[MidiNote, ...], size: int) -> list[tuple[int, ...]]:
    pitches = [note.pitch for note in melody]
    intervals = [right - left for left, right in zip(pitches, pitches[1:])]
    return [tuple(intervals[idx : idx + size]) for idx in range(0, max(0, len(intervals) - size + 1))]


def motif_repetition_score(melody: tuple[MidiNote, ...]) -> tuple[float, tuple[int, ...] | None, list[int]]:
    if len(melody) < 8:
        return 0.0, None, []
    all_windows: list[tuple[int, ...]] = []
    starts: dict[tuple[int, ...], list[int]] = {}
    for size in (3, 4):
        windows = motif_windows(melody, size)
        for idx, window in enumerate(windows):
            if len(set(window)) <= 1 and abs(sum(window)) <= 1:
                continue
            all_windows.append(window)
            starts.setdefault(window, []).append(idx)
    if not all_windows:
        return 0.0, None, []

    counts = Counter(all_windows)
    motif, count = counts.most_common(1)[0]
    repeat_fraction = (count - 1) / max(1, len(all_windows) - 1)
    pitch_variety = len({note.pitch for note in melody})
    interval_variety = len({interval for window in all_windows for interval in window})
    variety_guard = min(1.0, pitch_variety / 7.0) * min(1.0, interval_variety / 5.0)
    count_bonus = min(1.0, (count - 1) / 3.0)
    score = (0.65 * min(1.0, repeat_fraction / 0.12) + 0.35 * count_bonus) * variety_guard
    return round(max(0.0, min(1.0, score)), 3), motif, starts.get(motif, [])


def hook_presence_score(
    melody: tuple[MidiNote, ...],
    features: MidiFeatures,
    motif_starts: list[int],
    motif_size: int,
) -> float:
    if not melody or not motif_starts:
        return 0.0
    high_segment = max(range(len(features.segment_arousal)), key=lambda idx: features.segment_arousal[idx])
    segment_ticks = max(1, features.total_ticks // max(1, len(features.segment_arousal)))
    hits = 0
    for start_idx in motif_starts:
        if start_idx >= len(melody):
            continue
        tick = melody[start_idx].start_tick
        segment = min(len(features.segment_arousal) - 1, tick // segment_ticks)
        if segment == high_segment:
            hits += 1
    if hits >= 2:
        return 1.0
    if hits == 1:
        return 0.65
    later_hits = sum(1 for idx in motif_starts if idx < len(melody) and melody[idx].start_tick >= segment_ticks)
    return 0.35 if later_hits else 0.0


def opening_salience_score(melody: tuple[MidiNote, ...], ticks_per_beat: int) -> float:
    if not melody:
        return 0.0
    opening_limit = 2 * 4 * ticks_per_beat
    opening = [note.pitch for note in melody if note.start_tick < opening_limit]
    if len(opening) < 4:
        return 0.0
    intervals = [right - left for left, right in zip(opening, opening[1:])]
    pitch_range = max(opening) - min(opening)
    interval_variety = len(set(intervals))
    note_score = min(1.0, len(opening) / 8.0)
    range_score = min(1.0, pitch_range / 7.0)
    variety_score = min(1.0, interval_variety / 4.0)
    return round(0.35 * note_score + 0.35 * range_score + 0.30 * variety_score, 3)


def score_memorability(notes: list[MidiNote], features: MidiFeatures) -> float:
    melody = melody_stream(notes)
    repetition, motif, starts = motif_repetition_score(melody)
    hook = hook_presence_score(melody, features, starts, len(motif or ()))
    opening = opening_salience_score(melody, features.ticks_per_beat)
    return round(0.50 * repetition + 0.30 * hook + 0.20 * opening, 3)


def score_musical_soundness(features: MidiFeatures) -> float:
    return score_sanity(features)


def segment_tick_ranges(features: MidiFeatures, plan: ObjectivePlan) -> tuple[tuple[int, int], ...]:
    if len(plan.segment_bars) == len(plan.arc) and sum(plan.segment_bars) > 0:
        total_bars = sum(max(1, bars) for bars in plan.segment_bars)
        ranges: list[tuple[int, int]] = []
        running = 0
        for bars in plan.segment_bars:
            start = int(features.total_ticks * running / total_bars)
            running += max(1, bars)
            end = int(features.total_ticks * running / total_bars)
            ranges.append((start, max(start + 1, end)))
        return tuple(ranges)

    segment_count = max(1, len(plan.arc))
    return tuple(
        (
            int(features.total_ticks * idx / segment_count),
            int(features.total_ticks * (idx + 1) / segment_count),
        )
        for idx in range(segment_count)
    )


def lyric_segment_index(line: LyricLine, plan: ObjectivePlan, fallback_index: int) -> int:
    labels = plan.segment_labels
    if labels and line.segment_label in labels:
        return labels.index(line.segment_label)
    if not plan.arc:
        return 0
    return min(len(plan.arc) - 1, fallback_index)


def score_word_melody_fit(lines: tuple[LyricLine, ...], notes: list[MidiNote], features: MidiFeatures, plan: ObjectivePlan) -> float:
    if not lines:
        return 0.0
    melody = melody_stream(notes)
    if not melody:
        return 0.0

    ranges = segment_tick_ranges(features, plan)
    grouped: dict[int, list[tuple[int, LyricLine]]] = {}
    for line_idx, line in enumerate(lines):
        segment_idx = lyric_segment_index(line, plan, line_idx)
        grouped.setdefault(segment_idx, []).append((line_idx, line))

    phrase_scores: list[float] = []
    bar_ticks = features.ticks_per_beat * 4
    beat_ticks = features.ticks_per_beat
    for segment_idx, indexed_lines in grouped.items():
        if segment_idx >= len(ranges):
            continue
        segment_start, segment_end = ranges[segment_idx]
        segment_span = max(1, segment_end - segment_start)
        for local_idx, (_line_idx, line) in enumerate(indexed_lines):
            phrase_start = int(segment_start + segment_span * local_idx / len(indexed_lines))
            phrase_end = int(segment_start + segment_span * (local_idx + 1) / len(indexed_lines))
            phrase_notes = [note for note in melody if phrase_start <= note.start_tick < phrase_end]
            mora_count = count_mora(line.reading_kana)
            count_fit = count_similarity(mora_count, len(phrase_notes))
            if phrase_notes:
                first_start = phrase_notes[0].start_tick
                downbeat_offset = min(first_start % bar_ticks, bar_ticks - (first_start % bar_ticks))
                beat_offset = min(first_start % beat_ticks, beat_ticks - (first_start % beat_ticks))
                if downbeat_offset <= features.ticks_per_beat // 10:
                    strong_start = 1.0
                elif beat_offset <= features.ticks_per_beat // 10:
                    strong_start = 0.72
                else:
                    strong_start = 0.45
            else:
                strong_start = 0.0
            phrase_scores.append(0.82 * count_fit + 0.18 * strong_start)

    if not phrase_scores:
        return 0.0
    return round(max(0.0, min(1.0, mean(phrase_scores))), 3)


def extract_features_and_notes(midi_path: Path, wav_path: Path | None, segments: int) -> tuple[MidiFeatures, list[MidiNote]]:
    ticks_per_beat, notes, tempos_us, programs = parse_midi(midi_path)
    tempo_us = tempos_us[0] if tempos_us else 500_000
    tempo_bpm = 60_000_000 / tempo_us
    total_ticks = max((note.end_tick for note in notes), default=ticks_per_beat)
    total_beats = total_ticks / ticks_per_beat
    total_seconds = total_beats * 60.0 / tempo_bpm
    melodic = [note for note in notes if note.channel != DRUM_CHANNEL]
    drums = [note for note in notes if note.channel == DRUM_CHANNEL]
    key, mode, confidence, _histogram = detect_key_mode(notes)
    segment_rms = read_wav_segment_rms(wav_path, segments)
    segment_arousal, segment_density, segment_velocity = segment_features(
        notes,
        total_ticks,
        ticks_per_beat,
        segments,
        segment_rms,
    )
    features = MidiFeatures(
        ticks_per_beat=ticks_per_beat,
        tempo_bpm=round(tempo_bpm, 3),
        total_ticks=total_ticks,
        total_beats=round(total_beats, 3),
        total_seconds=round(total_seconds, 3),
        note_count=len(notes),
        melodic_note_count=len(melodic),
        drum_note_count=len(drums),
        detected_key=key,
        detected_mode=mode,
        key_confidence=confidence,
        pitch_in_scale_rate=pitch_in_scale_rate(notes, key, mode),
        rhythmic_grid_rate=rhythmic_grid_rate(notes, ticks_per_beat),
        program_numbers=tuple(sorted(set(programs))),
        segment_arousal=segment_arousal,
        segment_note_density=segment_density,
        segment_velocity=segment_velocity,
        segment_rms=segment_rms,
    )
    return features, notes


def objective_score(plan: ObjectivePlan, midi_path: Path, wav_path: Path | None = None) -> ObjectiveResult:
    features, notes = extract_features_and_notes(midi_path, wav_path, len(plan.arc))
    sub_scores = {
        "emotional_congruence": score_emotional_congruence(features, plan),
        "narrative_arc": score_narrative_arc(features, plan),
        "memorability": score_memorability(notes, features),
        "musical_soundness": score_musical_soundness(features),
    }
    if plan.lyrics:
        sub_scores["lyric_rhyme"] = lyric_rhyme_score(plan.lyrics)
        sub_scores["lyric_prosody"] = lyric_prosody_score(plan.lyrics)
        sub_scores["word_melody_fit"] = score_word_melody_fit(plan.lyrics, notes, features, plan)
        sub_scores["vocal"] = round(
            0.30 * sub_scores["lyric_rhyme"]
            + 0.30 * sub_scores["lyric_prosody"]
            + 0.40 * sub_scores["word_melody_fit"],
            3,
        )
        weights = {
            "emotional_congruence": 0.168,
            "narrative_arc": 0.252,
            "memorability": 0.210,
            "musical_soundness": 0.210,
            "vocal": 0.160,
        }
        weight_text = (
            "Rubric v2+vocal weights: emotional_congruence=0.168, narrative_arc=0.252, "
            "memorability=0.210, musical_soundness=0.210, vocal=0.160"
        )
    else:
        weights = {
            "emotional_congruence": 0.20,
            "narrative_arc": 0.30,
            "memorability": 0.25,
            "musical_soundness": 0.25,
        }
        weight_text = (
            "Rubric v2 weights: emotional_congruence=0.20, narrative_arc=0.30, "
            "memorability=0.25, musical_soundness=0.25"
        )
    score = round(sum(sub_scores[name] * weights[name] for name in weights), 3)
    threshold = 0.72
    lyric_counts = [count_mora(line.reading_kana) for line in plan.lyrics]
    breakdown = (
        weight_text,
        f"Emotional congruence inputs: mode target={plan.mode}, detected={features.detected_key} {features.detected_mode}; "
        f"tempo target={plan.tempo_min:.0f}-{plan.tempo_max:.0f} BPM, detected={features.tempo_bpm:.1f} BPM; "
        f"target mean arousal={round(mean(plan_arc_to_unit(plan.arc)), 3) if plan.arc else 0.0}, "
        f"realized={round(mean(realized_arc_to_unit(features.segment_arousal)), 3) if features.segment_arousal else 0.0}",
        f"Narrative arc: target_raw={tuple(round(x, 3) for x in plan.arc)}, target_unit={plan_arc_to_unit(plan.arc)}, "
        f"realized_raw={features.segment_arousal}, realized_unit={realized_arc_to_unit(features.segment_arousal)}",
        f"Memorability: lead melody notes={len(melody_stream(notes))}, score={sub_scores['memorability']}",
        f"Vocal axes: active={bool(plan.lyrics)}, lyric_mora_counts={lyric_counts}, "
        f"rhyme={sub_scores.get('lyric_rhyme')}, prosody={sub_scores.get('lyric_prosody')}, "
        f"word_melody_fit={sub_scores.get('word_melody_fit')}",
        f"Instrumentation hints={plan.instrumentation_hints}, programs={features.program_numbers}, drums={features.drum_note_count}",
        f"Soundness: notes={features.note_count}, pitch_in_scale={features.pitch_in_scale_rate}, grid={features.rhythmic_grid_rate}",
    )
    return ObjectiveResult(
        objective_score=score,
        passed=score >= threshold,
        threshold=threshold,
        sub_scores=sub_scores,
        features=features,
        plan=plan,
        breakdown=breakdown,
    )


def _clamp01(value: float) -> float:
    return max(0.0, min(1.0, value))


def _safe_corr01(left: tuple[float, ...], right: tuple[float, ...]) -> float:
    if len(left) < 2 or len(right) < 2 or len(left) != len(right):
        return 0.0
    try:
        corr = pearson(left, right)
    except Exception:  # noqa: BLE001 - objective must degrade deterministically.
        return 0.0
    if math.isnan(corr):
        return 0.0
    return _clamp01((corr + 1.0) / 2.0)


def _segment_means(values: Any, times: Any, duration: float, segments: int) -> tuple[float, ...]:
    import numpy as np

    result: list[float] = []
    for segment_idx in range(max(1, segments)):
        start = duration * segment_idx / max(1, segments)
        end = duration * (segment_idx + 1) / max(1, segments)
        mask = (times >= start) & (times < end)
        result.append(float(np.mean(values[mask])) if np.any(mask) else 0.0)
    return tuple(result)


def _audio_key_mode(chroma: Any) -> tuple[str, str, float]:
    import numpy as np

    if chroma.size == 0:
        return "C", "ambiguous", 0.0
    profile = np.maximum(chroma.mean(axis=1), 0.0)
    total = float(profile.sum())
    if total <= 0.0:
        return "C", "ambiguous", 0.0
    profile = profile / total
    major = np.asarray(MAJOR_PROFILE, dtype=np.float64)
    minor = np.asarray(MINOR_PROFILE, dtype=np.float64)
    major = major / major.sum()
    minor = minor / minor.sum()
    scores: list[tuple[float, str, str]] = []
    for root in range(12):
        scores.append((float(np.dot(profile, np.roll(major, root))), NOTE_NAMES[root], "major"))
        scores.append((float(np.dot(profile, np.roll(minor, root))), NOTE_NAMES[root], "minor"))
    scores.sort(reverse=True)
    top = scores[0]
    second = scores[1] if len(scores) > 1 else (0.0, "", "")
    clarity = _clamp01((top[0] - second[0]) * 30.0)
    return top[1], top[2], round(clarity, 3)


def _chorus_index(plan: ObjectivePlan) -> int:
    labels = tuple(label.lower() for label in plan.segment_labels)
    for idx, label in enumerate(labels):
        if label == "chorus" or label.startswith("chorus_") or label.startswith("chorus "):
            return idx
    for idx, label in enumerate(labels):
        if "chorus" in label or "hook" in label or "climax" in label:
            return idx
    target = plan_arc_to_unit(plan.arc)
    if target:
        return max(range(len(target)), key=lambda idx: target[idx])
    return 0


def _audio_repeated_sections(chroma: Any, frame_times: Any, duration: float, segments: int) -> tuple[tuple[int, int, float], ...]:
    import numpy as np

    if chroma.size == 0 or segments <= 1:
        return ()
    means = []
    for segment_idx in range(segments):
        start = duration * segment_idx / segments
        end = duration * (segment_idx + 1) / segments
        mask = (frame_times >= start) & (frame_times < end)
        if not np.any(mask):
            means.append(np.zeros((chroma.shape[0],), dtype=np.float64))
        else:
            vector = chroma[:, mask].mean(axis=1)
            norm = float(np.linalg.norm(vector))
            means.append(vector / norm if norm > 0 else vector)
    pairs: list[tuple[int, int, float]] = []
    for left in range(segments):
        for right in range(left + 1, segments):
            similarity = float(np.dot(means[left], means[right]))
            if similarity >= 0.72:
                pairs.append((left, right, round(_clamp01(similarity), 3)))
    pairs.sort(key=lambda item: item[2], reverse=True)
    return tuple(pairs[:6])


def extract_audio_features(wav_path: Path, plan: ObjectivePlan) -> AudioFeatures:
    import librosa
    import numpy as np

    audio, sr = librosa.load(wav_path, sr=None, mono=True)
    if audio.size == 0:
        raise ValueError(f"empty audio file: {wav_path}")
    if np.isnan(audio).any() or np.isinf(audio).any():
        audio = np.nan_to_num(audio, nan=0.0, posinf=0.0, neginf=0.0)
    duration = float(librosa.get_duration(y=audio, sr=sr))
    segment_count = max(1, len(plan.arc))
    labels = plan.segment_labels if len(plan.segment_labels) == segment_count else tuple(
        f"segment_{idx + 1}" for idx in range(segment_count)
    )

    hop = 512
    rms = librosa.feature.rms(y=audio, frame_length=2048, hop_length=hop)[0]
    rms_times = librosa.frames_to_time(tuple(range(len(rms))), sr=sr, hop_length=hop)
    rms_norm = rms / max(float(rms.max()), 1e-8)
    onset_env = librosa.onset.onset_strength(y=audio, sr=sr, hop_length=hop)
    onset_times = librosa.frames_to_time(tuple(range(len(onset_env))), sr=sr, hop_length=hop)
    onset_norm = onset_env / max(float(onset_env.max()), 1e-8) if onset_env.size else onset_env
    segment_rms = _segment_means(rms_norm, rms_times, duration, segment_count)
    segment_onset = _segment_means(onset_norm, onset_times, duration, segment_count)

    tempo_raw, beats = librosa.beat.beat_track(y=audio, sr=sr)
    tempo = float(np.asarray(tempo_raw).reshape(-1)[0]) if np.asarray(tempo_raw).size else 0.0
    chroma = librosa.feature.chroma_cqt(y=audio, sr=sr, hop_length=hop)
    key, mode, key_clarity = _audio_key_mode(chroma)
    chroma_times = librosa.frames_to_time(tuple(range(chroma.shape[1])), sr=sr, hop_length=hop)
    repeated = _audio_repeated_sections(chroma, chroma_times, duration, segment_count)
    centroid = librosa.feature.spectral_centroid(y=audio, sr=sr, hop_length=hop)[0]
    brightness = _clamp01(float(centroid.mean()) / 5500.0) if centroid.size else 0.0
    peak_abs = float(np.max(np.abs(audio)))
    clipping_ratio = float(np.mean(np.abs(audio) >= 0.999))
    silence_ratio = float(np.mean(rms_norm < 0.02)) if rms_norm.size else 1.0
    chorus_idx = min(segment_count - 1, _chorus_index(plan))
    chorus_is_peak = segment_rms[chorus_idx] >= max(segment_rms) - 1e-6
    return AudioFeatures(
        sample_rate=int(sr),
        duration_sec=round(duration, 3),
        tempo_bpm=round(tempo, 3),
        beat_count=int(len(beats)),
        detected_key=key,
        detected_mode=mode,
        key_clarity=key_clarity,
        brightness=round(brightness, 3),
        mean_rms=round(float(rms.mean()), 6) if rms.size else 0.0,
        mean_onset_strength=round(float(onset_env.mean()), 6) if onset_env.size else 0.0,
        peak_abs=round(peak_abs, 4),
        clipping_ratio=round(clipping_ratio, 6),
        silence_ratio=round(silence_ratio, 4),
        segment_labels=tuple(labels),
        segment_rms=tuple(round(float(value), 4) for value in segment_rms),
        segment_onset=tuple(round(float(value), 4) for value in segment_onset),
        chorus_index=chorus_idx,
        chorus_is_peak=chorus_is_peak,
        repeated_sections=repeated,
    )


def score_audio_arc(features: AudioFeatures, plan: ObjectivePlan) -> dict[str, Any]:
    target = plan_arc_to_unit(plan.arc)
    realized = tuple(float(value) for value in features.segment_rms)
    if not target or len(target) != len(realized):
        score = 0.0
        trend = 0.0
        corr = 0.0
        level = 0.0
    else:
        comparisons = 0
        matches = 0
        for left, right in zip(range(len(target) - 1), range(1, len(target))):
            target_delta = target[right] - target[left]
            target_dir = direction(target_delta, 0.04)
            if target_dir == 0:
                continue
            realized_delta = realized[right] - realized[left]
            realized_threshold = max(0.035, abs(target_delta) * 0.25)
            realized_dir = direction(realized_delta, realized_threshold)
            comparisons += 1
            matches += int(realized_dir == target_dir)
        trend = matches / comparisons if comparisons else 1.0
        corr = _safe_corr01(realized, target)
        level = _clamp01(1.0 - mean(abs(a - b) for a, b in zip(realized, target)) / 0.70)
        score = 0.70 * trend + 0.20 * corr + 0.10 * level
        target_range = max(target) - min(target)
        realized_range = max(realized) - min(realized)
        if target_range >= 0.18:
            range_ratio = min(1.0, realized_range / max(1e-6, target_range * 0.75))
            score *= 0.25 + 0.75 * range_ratio
    if features.chorus_is_peak:
        score = min(1.0, score + 0.04)
    else:
        score *= 0.88
    return {
        "score": round(_clamp01(score), 3),
        "realized_energy_curve": list(features.segment_rms),
        "target_curve": list(target),
        "chorus_is_peak": features.chorus_is_peak,
        "trend": round(trend, 3),
        "corr": round(corr, 3),
        "level": round(level, 3),
    }


def score_audio_hook(features: AudioFeatures) -> dict[str, Any]:
    if not features.repeated_sections:
        repetition = 0.0
        chorus_detected = False
    else:
        best = max(score for _left, _right, score in features.repeated_sections)
        pair_count_score = min(1.0, len(features.repeated_sections) / 3.0)
        repetition = _clamp01(0.70 * best + 0.30 * pair_count_score)
        chorus_detected = any(
            left == features.chorus_index or right == features.chorus_index
            for left, right, _score in features.repeated_sections
        )
    opening_salience = _clamp01(0.50 * features.segment_rms[0] + 0.50 * features.segment_onset[0])
    score = 0.60 * repetition + 0.25 * (1.0 if chorus_detected else 0.0) + 0.15 * opening_salience
    flat_penalty = 0.55 if max(features.segment_rms) - min(features.segment_rms) < 0.04 else 1.0
    return {
        "score": round(_clamp01(score * flat_penalty), 3),
        "repeated_sections": [list(item) for item in features.repeated_sections],
        "chorus_detected": chorus_detected,
        "opening_salience": round(opening_salience, 3),
    }


def score_audio_congruence(features: AudioFeatures, plan: ObjectivePlan) -> dict[str, Any]:
    mode = 1.0 if features.detected_mode == plan.mode else 0.25 if features.key_clarity < 0.20 else 0.0
    tempo = score_tempo(features.tempo_bpm, plan)
    target_energy = mean(plan_arc_to_unit(plan.arc)) if plan.arc else 0.5
    realized_energy = mean(features.segment_rms) if features.segment_rms else 0.0
    energy = _clamp01(1.0 - abs(target_energy - realized_energy) / 0.75)
    score = 0.45 * mode + 0.35 * tempo + 0.20 * energy
    return {
        "score": round(_clamp01(score), 3),
        "tempo": features.tempo_bpm,
        "mode": features.detected_mode,
        "key": features.detected_key,
        "brightness": features.brightness,
        "energy": round(realized_energy, 3),
        "mode_score": round(mode, 3),
        "tempo_score": tempo,
        "energy_score": round(energy, 3),
    }


def score_audio_soundness(features: AudioFeatures) -> dict[str, Any]:
    if features.beat_count >= 4 and features.tempo_bpm > 0:
        tempo_stable = True
        tempo_score = 1.0
    else:
        tempo_stable = False
        tempo_score = 0.0
    clean = 1.0 if features.clipping_ratio < 0.001 and features.peak_abs <= 1.0 and features.silence_ratio < 0.60 else 0.0
    score = 0.40 * tempo_score + 0.30 * features.key_clarity + 0.30 * clean
    return {
        "score": round(_clamp01(score), 3),
        "tempo_stable": tempo_stable,
        "key_clarity": features.key_clarity,
        "artifacts": not bool(clean),
        "clipping_ratio": features.clipping_ratio,
        "silence_ratio": features.silence_ratio,
    }


def score_audio_vocal(
    plan: ObjectivePlan,
    *,
    transcript_text: str | None = None,
) -> dict[str, Any]:
    if not plan.lyrics:
        return {"rhyme": 0.0, "prosody": 0.0, "lyric_adherence": 0.0}
    rhyme = lyric_rhyme_score(plan.lyrics)
    prosody = lyric_prosody_score(plan.lyrics)
    alignment = score_text_alignment(plan.lyrics, transcript_text)
    lyric_adherence = float(alignment["lyric_adherence"])
    return {
        "rhyme": rhyme,
        "prosody": prosody,
        "lyric_adherence": round(lyric_adherence, 3),
        "alignment_raw_similarity": alignment["raw_similarity"],
        "alignment_char_similarity": alignment["char_similarity"],
        "alignment_mora_similarity": alignment["mora_similarity"],
        "alignment_line_coverage": alignment.get("line_coverage", 0.0),
        "alignment_anchor_phrase_coverage": alignment.get("anchor_phrase_coverage", 0.0),
        "alignment_transcript_precision": alignment.get("transcript_precision", 0.0),
        "alignment_global_order_similarity": alignment.get("global_order_similarity", 0.0),
        "desk_reject": bool(alignment.get("desk_reject", False)),
        "desk_reject_reason": alignment.get("desk_reject_reason", ""),
        "desk_reject_raw_below": alignment.get("desk_reject_raw_below", 0.0),
    }


def audio_objective_score(
    plan: ObjectivePlan,
    wav_path: Path,
    *,
    transcript_text: str | None = None,
    # Minimal V1 changes the score scale from the old 5-axis blend to a
    # lyric-adherence + soundness blend. This threshold must be re-tuned
    # empirically by callers; keeping the default preserves API compatibility.
    threshold: float = 0.72,
) -> AudioObjectiveResult:
    features = extract_audio_features(wav_path, plan)
    arc = score_audio_arc(features, plan)
    hook = score_audio_hook(features)
    congruence = score_audio_congruence(features, plan)
    soundness = score_audio_soundness(features)
    vocal = score_audio_vocal(plan, transcript_text=transcript_text)
    if plan.lyrics:
        lyric_score = 0.70 * vocal["lyric_adherence"] + 0.30 * vocal["prosody"]
        objective_score = 0.65 * lyric_score + 0.35 * soundness["score"]
    else:
        lyric_score = 0.0
        objective_score = soundness["score"]
    top_fix: dict[str, str] = {}
    if vocal.get("desk_reject"):
        top_fix = {
            "control": "lyrics|caption|seed",
            "change": "desk rejected for low acoustic lyric overlap; use clearer normal Japanese lyrics, shorter hook, or reroll seed",
        }
    elif arc["score"] < 0.55:
        top_fix = {
            "control": "structure_tags|caption",
            "change": "mark verses restrained and chorus anthemic/explosive; request dynamic build into chorus",
        }
    elif hook["score"] < 0.50:
        top_fix = {
            "control": "lyrics|caption",
            "change": "make chorus line shorter and repeated; request memorable repeated chorus hook",
        }
    elif soundness["score"] < 0.55:
        top_fix = {"control": "seed|mode_turbo_sft", "change": "reroll seed or switch turbo to SFT/base for cleaner audio"}
    objective = {
        "arc": arc,
        "hook": hook,
        "congruence": congruence,
        "soundness": soundness,
        "vocal": {
            **vocal,
            "score": round(lyric_score, 3),
        },
        "lyric_score": round(lyric_score, 3),
        "objective_score": round(_clamp01(objective_score), 3),
        "scoring_policy": "minimal_v1_lyrics_soundness_only",
    }
    subjective = {
        "A1_feature_text": (
            f"tempo={features.tempo_bpm:.1f}, mode={features.detected_key} {features.detected_mode}, "
            f"energy_curve={features.segment_rms}, chorus_is_peak={features.chorus_is_peak}, "
            f"artifact_clipping={features.clipping_ratio}"
        ),
        "A2_listen_desc": "",
        "per_axis": [],
    }
    desk_reject = bool(vocal.get("desk_reject", False))
    decision = {
        "passed": objective["objective_score"] >= threshold and not desk_reject,
        "threshold": threshold,
        "threshold_note": "Minimal V1 score scale changed to lyric_score + soundness; threshold requires empirical re-tuning.",
        "desk_reject": desk_reject,
        "desk_reject_axes": ["lyric_adherence"] if desk_reject else [],
        "selected": False,
        "top_fix": top_fix,
    }
    breakdown = (
        "Audio scoring policy minimal_v1_lyrics_soundness_only: objective_score uses only lyric_score + soundness.",
        "Weights with lyrics: lyric_score=(0.70*lyric_adherence + 0.30*prosody); objective_score=0.65*lyric_score + 0.35*soundness. Without lyrics: objective_score=soundness.",
        "Arc, hook, and congruence are diagnostic-only in Minimal V1 and do not enter objective_score.",
        f"Arc: target={arc['target_curve']}, realized={arc['realized_energy_curve']}, chorus_peak={arc['chorus_is_peak']}, score={arc['score']}",
        f"Hook: repeated_sections={hook['repeated_sections']}, chorus_detected={hook['chorus_detected']}, score={hook['score']}",
        f"Congruence: tempo={features.tempo_bpm}, key={features.detected_key} {features.detected_mode}, score={congruence['score']}",
        f"Soundness: clipping={features.clipping_ratio}, silence={features.silence_ratio}, score={soundness['score']}",
        f"Vocal: lyric_adherence={vocal['lyric_adherence']}, prosody={vocal['prosody']}, lyric_score={round(lyric_score, 3)}, raw={vocal.get('alignment_raw_similarity')}, desk_reject={desk_reject}",
    )
    return AudioObjectiveResult(
        objective=objective,
        subjective=subjective,
        decision=decision,
        features=features,
        plan=plan,
        breakdown=breakdown,
    )


def preset_plan(name: str) -> ObjectivePlan:
    presets = {
        "battle": ObjectivePlan(
            title="Battle / shounen objective target",
            mode="minor",
            tempo_min=145,
            tempo_max=170,
            arc=(-0.15, 0.45, 0.90),
            instrumentation_hints=("brass", "distorted guitar", "drums", "bass"),
        ),
        "healing": ObjectivePlan(
            title="Healing / iyashikei objective target",
            mode="major",
            tempo_min=70,
            tempo_max=100,
            arc=(-0.55, -0.15, -0.45),
            instrumentation_hints=("piano", "strings"),
        ),
    }
    try:
        return presets[name]
    except KeyError as exc:
        raise ValueError(f"unknown plan preset {name!r}; choose from {sorted(presets)}") from exc


def plan_from_json(path: Path) -> ObjectivePlan:
    raw: dict[str, Any] = json.loads(path.read_text())
    tempo = raw.get("tempo_bpm", raw.get("tempo_range", raw.get("tempo")))
    if isinstance(tempo, (list, tuple)):
        tempo_min = float(tempo[0])
        tempo_max = float(tempo[1])
    elif isinstance(tempo, dict):
        tempo_min = float(tempo.get("min", tempo.get("tempo_min")))
        tempo_max = float(tempo.get("max", tempo.get("tempo_max")))
    else:
        center = float(tempo)
        tempo_min = center * 0.9
        tempo_max = center * 1.1

    raw_arc = raw.get("arc", raw.get("emotional_arc", []))
    arc_values = []
    segment_labels = []
    segment_bars = []
    for item in raw_arc:
        if isinstance(item, dict):
            arc_values.append(float(item.get("arousal", item.get("target_arousal"))))
            segment_labels.append(str(item.get("label", f"segment_{len(segment_labels) + 1}")))
            segment_bars.append(max(1, int(item.get("bars", 1))))
        else:
            arc_values.append(float(item))
            segment_labels.append(f"segment_{len(segment_labels) + 1}")
            segment_bars.append(1)

    lyrics: list[LyricLine] = []
    for idx, item in enumerate(raw.get("lyrics", []) or []):
        if not isinstance(item, dict):
            continue
        default_label = segment_labels[min(idx, len(segment_labels) - 1)] if segment_labels else ""
        lyrics.append(
            LyricLine(
                segment_label=str(item.get("segment_label", default_label)),
                text_japanese=str(item.get("text_japanese", item.get("text", ""))),
                reading_kana=str(item.get("reading_kana", item.get("kana", item.get("reading", "")))),
                translation_english=str(item.get("translation_english", item.get("translation", ""))),
            )
        )

    return ObjectivePlan(
        title=str(raw.get("title", "")),
        mode=str(raw["mode"]),
        tempo_min=tempo_min,
        tempo_max=tempo_max,
        arc=tuple(arc_values),
        instrumentation_hints=tuple(raw.get("instrumentation_hints", ())),
        segment_labels=tuple(segment_labels),
        segment_bars=tuple(segment_bars),
        lyrics=tuple(lyrics),
    )


def json_default(value: Any) -> Any:
    if hasattr(value, "__dataclass_fields__"):
        return asdict(value)
    if isinstance(value, tuple):
        return list(value)
    raise TypeError(f"cannot serialize {type(value)!r}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Deterministically score MIDI/audio against a music plan.")
    parser.add_argument("--midi", type=Path, required=True)
    parser.add_argument("--wav", type=Path)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--plan-json", type=Path)
    source.add_argument("--plan-preset", choices=["battle", "healing"])
    parser.add_argument("--summary-json", type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    plan = preset_plan(args.plan_preset) if args.plan_preset else plan_from_json(args.plan_json)
    result = objective_score(plan, args.midi, args.wav)
    payload = asdict(result)
    print(json.dumps(payload, indent=2, default=json_default))
    if args.summary_json:
        args.summary_json.parent.mkdir(parents=True, exist_ok=True)
        args.summary_json.write_text(json.dumps(payload, indent=2, default=json_default) + "\n")


if __name__ == "__main__":
    main()
