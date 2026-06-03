"""Fixed-tool lyric alignment for ACE full-mix vocals.

This module is part of the deterministic measurement layer. It may call fixed
extractors (Demucs and faster-whisper), but it never asks an LLM to judge a
candidate.
"""

from __future__ import annotations

import difflib
import json
import os
import re
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import librosa
import numpy as np
import soundfile as sf

from compose.lyrics import LyricLine, katakana_to_hiragana, mora_tokens


_MODEL_DIR = Path(os.environ.get("MODEL_DIR", "models"))


JAPANESE_CHAR_RE = re.compile(r"[\u3040-\u30ff\u3400-\u9fff々〆ヵヶー]")
STRUCTURE_TAG_RE = re.compile(r"^\s*\[[^\]]+\]\s*$")
LYRIC_FULL_CREDIT_AT = 0.80
LYRIC_LINEAR_FROM = 0.35
LYRIC_DESK_REJECT_RAW_BELOW = 0.30
LYRIC_DESK_REJECT_SCORE_BELOW = 0.25


@dataclass(frozen=True)
class VadSlice:
    index: int
    start_sec: float
    end_sec: float
    duration_sec: float
    path: str


def normalize_japanese_chars(text: str) -> str:
    normalized = katakana_to_hiragana(text)
    return "".join(char for char in normalized if JAPANESE_CHAR_RE.match(char))


def structure_label_from_tag(tag: str) -> str:
    text = tag.strip().strip("[]").split("-", 1)[0].strip().lower()
    text = re.sub(r"[^a-z0-9]+", "_", text).strip("_")
    return text or "segment"


def optional_reading_kana(text: str) -> tuple[str, str]:
    """Return a deterministic reading when an optional local G2P exists.

    The cluster image currently lacks pyopenjtalk/pykakasi, so the usual path is
    the explicit fallback. Keeping the hook here lets the metric improve without
    changing its deterministic contract once a fixed G2P is installed.
    """

    try:  # pragma: no cover - optional environment dependency.
        import pyopenjtalk

        reading = pyopenjtalk.g2p(text, kana=True)
        return normalize_japanese_chars(reading), "pyopenjtalk"
    except Exception:
        pass
    try:  # pragma: no cover - optional environment dependency.
        import pykakasi

        kakasi = pykakasi.kakasi()
        rows = kakasi.convert(text)
        reading = "".join(str(row.get("hira", row.get("kana", ""))) for row in rows)
        return normalize_japanese_chars(reading), "pykakasi"
    except Exception:
        pass
    return normalize_japanese_chars(text), "surface_fallback_no_g2p"


def best_reference_line(text: str, reference_lines: tuple[LyricLine, ...]) -> LyricLine | None:
    normalized = normalize_japanese_chars(text)
    if not normalized:
        return None
    best: tuple[float, LyricLine] | None = None
    for line in reference_lines:
        ref_text = normalize_japanese_chars(line.text_japanese)
        ref_kana = normalize_japanese_chars(line.reading_kana)
        score = max(sequence_similarity(ref_text, normalized), sequence_similarity(ref_kana, normalized))
        if best is None or score > best[0]:
            best = (score, line)
    if best and best[0] >= 0.82:
        return best[1]
    return None


def lyric_lines_from_ace_lyrics(
    lyrics_text: str,
    *,
    reference_lines: tuple[LyricLine, ...] = (),
) -> tuple[LyricLine, ...]:
    """Parse the exact ACE lyrics string into scoring lines.

    Structure tags are retained only as segment labels. If the ACE line is a
    kana rendering of a known plan line, keep the original Japanese surface as
    an alternate evidence path so Whisper kanji output can still match.
    """

    lines: list[LyricLine] = []
    current_label = "segment"
    for raw_line in lyrics_text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if STRUCTURE_TAG_RE.match(line):
            current_label = structure_label_from_tag(line)
            continue
        normalized = normalize_japanese_chars(line)
        if not normalized:
            continue
        reference = best_reference_line(line, reference_lines)
        text_japanese = reference.text_japanese if reference else line
        reading_kana = reference.reading_kana if reference else line
        lines.append(
            LyricLine(
                segment_label=current_label,
                text_japanese=text_japanese,
                reading_kana=reading_kana,
                translation_english="",
            )
        )
    return tuple(lines)


def sequence_similarity(target: str, transcript: str) -> float:
    if not target or not transcript:
        return 0.0
    return float(difflib.SequenceMatcher(None, target, transcript, autojunk=False).ratio())


def soft_adherence(raw_similarity: float) -> float:
    raw = max(0.0, min(1.0, raw_similarity))
    if raw >= LYRIC_FULL_CREDIT_AT:
        return 1.0
    if raw >= LYRIC_LINEAR_FROM:
        return (raw - LYRIC_LINEAR_FROM) / (LYRIC_FULL_CREDIT_AT - LYRIC_LINEAR_FROM)
    return 0.0


def matching_blocks_coverage(target: str, transcript: str) -> float:
    if not target or not transcript:
        return 0.0
    matcher = difflib.SequenceMatcher(None, target, transcript, autojunk=False)
    matched = sum(block.size for block in matcher.get_matching_blocks())
    return min(1.0, matched / max(1, len(transcript)))


def best_span_similarity(query: str, text: str) -> dict[str, Any]:
    if not query or not text:
        return {"score": 0.0, "span": "", "start": 0, "end": 0}
    if query in text:
        start = text.index(query)
        return {"score": 1.0, "span": query, "start": start, "end": start + len(query)}
    if len(text) <= max(2, int(len(query) * 1.8)):
        return {
            "score": round(sequence_similarity(query, text), 4),
            "span": text,
            "start": 0,
            "end": len(text),
        }

    lengths = {
        max(1, int(round(len(query) * 0.65))),
        max(1, int(round(len(query) * 0.85))),
        len(query),
        max(1, int(round(len(query) * 1.20))),
        max(1, int(round(len(query) * 1.55))),
    }
    best = {"score": 0.0, "span": "", "start": 0, "end": 0}
    for win_len in sorted(length for length in lengths if length <= len(text)):
        step = max(1, win_len // 4)
        starts = list(range(0, max(1, len(text) - win_len + 1), step))
        final_start = max(0, len(text) - win_len)
        if starts[-1] != final_start:
            starts.append(final_start)
        for start in starts:
            end = min(len(text), start + win_len)
            span = text[start:end]
            score = sequence_similarity(query, span)
            if score > float(best["score"]):
                best = {"score": round(float(score), 4), "span": span, "start": start, "end": end}
    return best


def line_variants(line: LyricLine) -> tuple[dict[str, str], ...]:
    variants: list[dict[str, str]] = []
    text = normalize_japanese_chars(line.text_japanese)
    kana = normalize_japanese_chars(line.reading_kana)
    if text:
        variants.append({"kind": "surface", "text": text})
    if kana and kana != text:
        variants.append({"kind": "reading_kana", "text": kana})
    return tuple(variants)


def best_line_match(line: LyricLine, transcript_variants: tuple[dict[str, str], ...]) -> dict[str, Any]:
    best: dict[str, Any] = {
        "score": 0.0,
        "target": line.text_japanese,
        "target_reading": line.reading_kana,
        "target_variant_kind": "",
        "transcript_variant_kind": "",
        "best_transcript_span": "",
        "span_start": 0,
        "span_end": 0,
        "segment_label": line.segment_label,
    }
    for target_variant in line_variants(line):
        for transcript_variant in transcript_variants:
            span = best_span_similarity(target_variant["text"], transcript_variant["text"])
            if float(span["score"]) > float(best["score"]):
                best.update(
                    {
                        "score": float(span["score"]),
                        "target_variant_kind": target_variant["kind"],
                        "transcript_variant_kind": transcript_variant["kind"],
                        "best_transcript_span": span["span"],
                        "span_start": span["start"],
                        "span_end": span["end"],
                    }
                )
    best["score"] = round(float(best["score"]), 4)
    return best


def extract_anchors(text: str, *, min_len: int = 4, max_len: int = 6, stride: int = 2) -> tuple[str, ...]:
    if not text:
        return ()
    if len(text) <= max_len:
        return (text,) if len(text) >= 2 else ()
    anchors: list[str] = []
    for ngram_len in range(min_len, max_len + 1):
        if len(text) < ngram_len:
            continue
        for start in range(0, len(text) - ngram_len + 1, stride):
            anchors.append(text[start : start + ngram_len])
    seen: set[str] = set()
    unique: list[str] = []
    for anchor in anchors:
        if anchor in seen:
            continue
        seen.add(anchor)
        unique.append(anchor)
    return tuple(unique)


def anchor_match_score(anchor: str, texts: tuple[str, ...]) -> dict[str, Any]:
    best = {"score": 0.0, "anchor": anchor, "matched_text": "", "span": ""}
    for text in texts:
        span = best_span_similarity(anchor, text)
        if float(span["score"]) > float(best["score"]):
            best = {"score": float(span["score"]), "anchor": anchor, "matched_text": text, "span": span["span"]}
    best["score"] = round(float(best["score"]), 4)
    return best


def anchor_coverage(source_texts: tuple[str, ...], target_texts: tuple[str, ...]) -> dict[str, Any]:
    anchors: list[str] = []
    for text in source_texts:
        anchors.extend(extract_anchors(text))
    anchors = list(dict.fromkeys(anchors))
    if not anchors:
        return {"score": 0.0, "anchor_count": 0, "matched_count": 0, "matches": []}
    matches = [anchor_match_score(anchor, target_texts) for anchor in anchors]
    matched_count = sum(1 for item in matches if float(item["score"]) >= 0.78)
    score = sum(float(item["score"]) for item in matches) / len(matches)
    return {
        "score": round(score, 4),
        "anchor_count": len(anchors),
        "matched_count": matched_count,
        "matches": matches[:120],
    }


def weighted_line_coverage(line_matches: list[dict[str, Any]], lines: tuple[LyricLine, ...]) -> float:
    if not line_matches:
        return 0.0
    weights = [max(1, len(normalize_japanese_chars(line.reading_kana or line.text_japanese))) for line in lines]
    total = sum(weights)
    return sum(float(match["score"]) * weight for match, weight in zip(line_matches, weights, strict=False)) / max(1, total)


def score_text_alignment(lines: tuple[LyricLine, ...], transcript_text: str | None) -> dict[str, Any]:
    transcript = normalize_japanese_chars(transcript_text or "")
    target_text = normalize_japanese_chars("".join(line.text_japanese for line in lines))
    target_kana = normalize_japanese_chars("".join(line.reading_kana for line in lines))
    transcript_reading, reading_backend = optional_reading_kana(transcript_text or "")
    transcript_mora = "".join(mora_tokens(transcript_reading))
    target_mora = "".join(mora_tokens(target_kana))
    char_similarity = sequence_similarity(target_text, transcript)
    kana_surface_similarity = sequence_similarity(target_kana, transcript)
    mora_similarity = sequence_similarity(target_mora, transcript_mora)
    transcript_variants = tuple(
        item
        for item in (
            {"kind": "surface", "text": transcript},
            {"kind": "reading", "text": transcript_reading},
            {"kind": "mora", "text": transcript_mora},
        )
        if item["text"]
    )
    line_matches = [best_line_match(line, transcript_variants) for line in lines]
    line_coverage = weighted_line_coverage(line_matches, lines)
    target_variant_texts = tuple(text for text in (target_text, target_kana, target_mora) if text)
    transcript_variant_texts = tuple(text for text in (transcript, transcript_reading, transcript_mora) if text)
    anchor_report = anchor_coverage(target_variant_texts, transcript_variant_texts)
    precision_report = anchor_coverage(transcript_variant_texts, target_variant_texts)
    global_order_similarity = max(char_similarity, kana_surface_similarity, mora_similarity)
    transcript_precision = max(
        float(precision_report["score"]),
        matching_blocks_coverage(target_text, transcript),
        matching_blocks_coverage(target_kana, transcript_reading),
    )
    raw_similarity = (
        0.35 * line_coverage
        + 0.25 * float(anchor_report["score"])
        + 0.20 * transcript_precision
        + 0.20 * global_order_similarity
    )
    lyric_adherence = soft_adherence(raw_similarity)
    desk_reject = raw_similarity < LYRIC_DESK_REJECT_RAW_BELOW or lyric_adherence < LYRIC_DESK_REJECT_SCORE_BELOW
    if raw_similarity < LYRIC_DESK_REJECT_RAW_BELOW:
        desk_reject_reason = f"lyric raw_similarity below {LYRIC_DESK_REJECT_RAW_BELOW:.2f}"
    elif lyric_adherence < LYRIC_DESK_REJECT_SCORE_BELOW:
        desk_reject_reason = f"lyric_adherence below {LYRIC_DESK_REJECT_SCORE_BELOW:.2f}"
    else:
        desk_reject_reason = ""
    return {
        "target_source": "candidate_or_plan_lyrics",
        "target_text_normalized": target_text,
        "target_kana_normalized": target_kana,
        "transcript_normalized": transcript,
        "transcript_reading_normalized": transcript_reading,
        "transcript_reading_backend": reading_backend,
        "char_similarity": round(char_similarity, 4),
        "kana_surface_similarity": round(kana_surface_similarity, 4),
        "mora_similarity": round(mora_similarity, 4),
        "global_order_similarity": round(global_order_similarity, 4),
        "line_coverage": round(line_coverage, 4),
        "anchor_phrase_coverage": anchor_report["score"],
        "transcript_precision": round(transcript_precision, 4),
        "raw_similarity": round(raw_similarity, 4),
        "lyric_adherence": round(lyric_adherence, 3),
        "desk_reject": bool(desk_reject),
        "desk_reject_reason": desk_reject_reason,
        "desk_reject_raw_below": LYRIC_DESK_REJECT_RAW_BELOW,
        "desk_reject_score_below": LYRIC_DESK_REJECT_SCORE_BELOW,
        "line_matches": line_matches,
        "anchor_matches": anchor_report,
        "transcript_anchor_precision": precision_report,
        "soft_threshold": {
            "policy": "strict coverage-first acoustic adherence with low-similarity desk reject",
            "formula": "0.35*line_coverage + 0.25*anchor_phrase_coverage + 0.20*transcript_precision + 0.20*global_order_similarity",
            "full_credit_at": LYRIC_FULL_CREDIT_AT,
            "linear_from": LYRIC_LINEAR_FROM,
            "desk_reject_raw_below": LYRIC_DESK_REJECT_RAW_BELOW,
            "desk_reject_score_below": LYRIC_DESK_REJECT_SCORE_BELOW,
            "below_linear": "0.0",
        },
    }


def demucs_vocal_path(work_dir: Path, wav_path: Path) -> Path:
    return work_dir / "demucs" / "htdemucs" / wav_path.stem / "vocals.wav"


def separate_vocals(
    wav_path: Path,
    work_dir: Path,
    *,
    device: str = "cuda",
    model: str = "htdemucs",
) -> dict[str, Any]:
    vocal_path = demucs_vocal_path(work_dir, wav_path)
    vocal_path.parent.mkdir(parents=True, exist_ok=True)
    started = time.time()
    try:
        import torch
        from demucs.apply import apply_model
        from demucs.audio import convert_audio
        from demucs.pretrained import get_model

        demucs_model = get_model(model)
        demucs_model.cpu()
        demucs_model.eval()
        audio, sr = sf.read(wav_path, always_2d=True, dtype="float32")
        wav = torch.from_numpy(audio.T)
        wav = convert_audio(wav, int(sr), int(demucs_model.samplerate), int(demucs_model.audio_channels))
        ref = wav.mean(0)
        ref_mean = ref.mean()
        ref_std = ref.std().clamp_min(1e-8)
        wav = (wav - ref_mean) / ref_std
        with torch.no_grad():
            sources = apply_model(
                demucs_model,
                wav[None],
                device=device,
                shifts=1,
                split=True,
                overlap=0.25,
                progress=False,
                num_workers=0,
            )[0]
        sources = sources * ref_std + ref_mean
        source_names = list(getattr(demucs_model, "sources", []))
        vocal_idx = source_names.index("vocals") if "vocals" in source_names else 0
        vocals = sources[vocal_idx].detach().cpu().numpy().T
        sf.write(vocal_path, vocals, int(demucs_model.samplerate))
        return {
            "cmd": ["python-api", "demucs.pretrained.get_model", model],
            "returncode": 0,
            "elapsed_sec": round(time.time() - started, 3),
            "stdout_tail": "",
            "stderr_tail": "",
            "vocal_stem": str(vocal_path),
            "ok": vocal_path.exists(),
            "loader": "soundfile+demucs_api",
            "source_names": source_names,
        }
    except Exception as exc:  # pragma: no cover - GPU/model dependent.
        return {
            "cmd": ["python-api", "demucs.pretrained.get_model", model],
            "returncode": 1,
            "elapsed_sec": round(time.time() - started, 3),
            "stdout_tail": "",
            "stderr_tail": repr(exc),
            "vocal_stem": str(vocal_path),
            "ok": False,
            "loader": "soundfile+demucs_api",
        }


def vad_slices(
    vocal_wav: Path,
    out_dir: Path,
    *,
    min_duration_sec: float = 0.65,
    merge_gap_sec: float = 0.35,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    audio, sr = librosa.load(vocal_wav, sr=None, mono=True)
    if audio.size == 0:
        return {"ok": False, "reason": "empty vocal stem", "slices": []}
    hop = 512
    rms = librosa.feature.rms(y=audio, frame_length=2048, hop_length=hop)[0]
    if rms.size == 0 or float(np.max(rms)) <= 1e-8:
        return {"ok": False, "reason": "silent vocal stem", "slices": []}
    rms_norm = rms / max(float(np.max(rms)), 1e-8)
    threshold = float(np.clip(np.median(rms_norm) + 0.35 * np.std(rms_norm), 0.045, 0.22))
    voiced = rms_norm >= threshold
    times = librosa.frames_to_time(np.arange(len(rms_norm)), sr=sr, hop_length=hop)

    raw_ranges: list[tuple[float, float]] = []
    start: float | None = None
    for idx, is_voiced in enumerate(voiced):
        if is_voiced and start is None:
            start = float(times[idx])
        elif not is_voiced and start is not None:
            raw_ranges.append((start, float(times[idx])))
            start = None
    if start is not None:
        raw_ranges.append((start, float(librosa.get_duration(y=audio, sr=sr))))

    merged: list[tuple[float, float]] = []
    for start_sec, end_sec in raw_ranges:
        if end_sec - start_sec < min_duration_sec:
            continue
        padded = (max(0.0, start_sec - 0.12), min(float(len(audio) / sr), end_sec + 0.18))
        if merged and padded[0] - merged[-1][1] <= merge_gap_sec:
            merged[-1] = (merged[-1][0], padded[1])
        else:
            merged.append(padded)

    slices: list[VadSlice] = []
    for idx, (start_sec, end_sec) in enumerate(merged):
        start_sample = max(0, int(start_sec * sr))
        end_sample = min(len(audio), int(end_sec * sr))
        if end_sample <= start_sample:
            continue
        path = out_dir / f"slice_{idx:02d}.wav"
        sf.write(path, audio[start_sample:end_sample], sr)
        slices.append(
            VadSlice(
                index=idx,
                start_sec=round(start_sec, 3),
                end_sec=round(end_sec, 3),
                duration_sec=round((end_sample - start_sample) / sr, 3),
                path=str(path),
            )
        )

    return {
        "ok": bool(slices),
        "sample_rate": int(sr),
        "threshold": round(threshold, 4),
        "rms_frame_count": int(len(rms_norm)),
        "slices": [asdict(item) for item in slices],
        "reason": "" if slices else "no voiced VAD slices after thresholding",
    }


def transcribe_slices(
    slices: list[dict[str, Any]],
    *,
    model_size: str = "large-v2",
    language: str = "ja",
    beam_size: int = 5,
    device: str = "cuda",
    compute_type: str = "float16",
    download_root: str = str(_MODEL_DIR / "hf_cache"),
) -> dict[str, Any]:
    started = time.time()
    try:
        from faster_whisper import WhisperModel
    except Exception as exc:  # pragma: no cover - env-dependent.
        return {"ok": False, "error": f"import faster_whisper failed: {exc!r}", "segments": [], "transcript_text": ""}

    try:
        model = WhisperModel(model_size, device=device, compute_type=compute_type, download_root=download_root)
    except Exception as exc:  # pragma: no cover - env-dependent.
        return {"ok": False, "error": f"load faster-whisper model failed: {exc!r}", "segments": [], "transcript_text": ""}

    transcript_parts: list[str] = []
    segment_rows: list[dict[str, Any]] = []
    for item in slices:
        path = str(item["path"])
        try:
            segments, info = model.transcribe(path, language=language, beam_size=beam_size, vad_filter=False)
            texts: list[str] = []
            for seg in segments:
                text = str(seg.text).strip()
                if text:
                    texts.append(text)
                    segment_rows.append(
                        {
                            "slice_index": item["index"],
                            "slice_path": path,
                            "start": round(float(seg.start), 3),
                            "end": round(float(seg.end), 3),
                            "text": text,
                        }
                    )
            transcript_parts.extend(texts)
            info_payload = {
                "language": getattr(info, "language", language),
                "language_probability": round(float(getattr(info, "language_probability", 0.0)), 4),
            }
        except Exception as exc:  # pragma: no cover - env-dependent.
            segment_rows.append({"slice_index": item["index"], "slice_path": path, "error": repr(exc)})
            info_payload = {"language": language, "language_probability": 0.0}

    return {
        "ok": bool(transcript_parts),
        "model_size": model_size,
        "language": language,
        "beam_size": beam_size,
        "device": device,
        "compute_type": compute_type,
        "elapsed_sec": round(time.time() - started, 3),
        "info": info_payload,
        "segments": segment_rows,
        "transcript_text": "".join(transcript_parts),
    }


def run_lyric_alignment(
    *,
    wav_path: Path,
    target_lines: tuple[LyricLine, ...],
    work_dir: Path,
    demucs_device: str = "cuda",
    whisper_device: str = "cuda",
    whisper_compute_type: str = "float16",
    fail_soft: bool = True,
) -> dict[str, Any]:
    work_dir.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {
        "wav": str(wav_path),
        "target_line_count": len(target_lines),
        "pipeline": ["demucs_htdemucs", "energy_vad_slices", "faster_whisper_large_v2", "order_aware_alignment"],
    }
    try:
        demucs = separate_vocals(wav_path, work_dir, device=demucs_device)
        report["demucs"] = demucs
        if not demucs["ok"]:
            raise RuntimeError("Demucs vocal separation failed")
        vad = vad_slices(Path(demucs["vocal_stem"]), work_dir / "vad_slices")
        report["vad"] = vad
        if not vad["ok"]:
            raise RuntimeError("VAD found no sung slices")
        whisper = transcribe_slices(
            vad["slices"],
            device=whisper_device,
            compute_type=whisper_compute_type,
        )
        report["whisper"] = whisper
        if not whisper["ok"]:
            raise RuntimeError("faster-whisper produced no transcript")
        report["transcript_text"] = whisper["transcript_text"]
        report["alignment"] = score_text_alignment(target_lines, whisper["transcript_text"])
        report["ok"] = True
    except Exception as exc:  # noqa: BLE001 - report-and-continue measurement path.
        report.setdefault("transcript_text", "")
        report["alignment"] = score_text_alignment(target_lines, "")
        report["ok"] = False
        report["error"] = repr(exc)
        if not fail_soft:
            raise
    (work_dir / "lyric_alignment.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return report
