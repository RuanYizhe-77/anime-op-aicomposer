"""Export per-candidate lyric-alignment audit folders from existing loop chains.

This is an offline evidence organizer. It does not generate new songs and does
not rerun Demucs or Whisper; it reuses the saved candidate WAVs, generation
input JSON, separated vocal stems, and transcripts, then recomputes the detailed
soft-alignment score with the current deterministic algorithm.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from compose.lyrics import LyricLine
from review.lyric_alignment import lyric_lines_from_ace_lyrics, score_text_alignment
from review.objective import json_default


DEFAULT_RUN_ROOTS = (
    Path("outputs/loops/swarm_tide_20260602_154253"),
    Path("outputs/loops/sunlit_cat_20260602_160130"),
    Path("outputs/loops/night_fog_detective_20260602_161901"),
)


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=json_default) + "\n", encoding="utf-8")


def safe_name(value: str) -> str:
    text = re.sub(r"[^A-Za-z0-9_.-]+", "_", value.strip())
    return re.sub(r"_+", "_", text).strip("_")


def link_or_copy(src: Path, dst: Path) -> dict[str, Any]:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if not src.exists():
        return {"src": str(src), "dst": str(dst), "ok": False, "method": "missing"}
    if dst.exists():
        dst.unlink()
    try:
        os.link(src, dst)
        method = "hardlink"
    except OSError:
        shutil.copy2(src, dst)
        method = "copy"
    return {"src": str(src), "dst": str(dst), "ok": True, "method": method}


def lyric_lines_from_plan(plan_path: Path) -> tuple[LyricLine, ...]:
    if not plan_path.exists():
        return ()
    raw = load_json(plan_path)
    lines: list[LyricLine] = []
    for item in raw.get("lyrics", []):
        if not isinstance(item, dict):
            continue
        lines.append(
            LyricLine(
                segment_label=str(item.get("segment_label", "segment")),
                text_japanese=str(item.get("text_japanese", "")),
                reading_kana=str(item.get("reading_kana", "")),
                translation_english=str(item.get("translation_english", "")),
            )
        )
    return tuple(lines)


def candidate_generation_input(round_dir: Path, role: str) -> Path:
    if role == "mutation":
        return round_dir / "mutation_generation" / "input.json"
    return round_dir / "base_generation" / "input.json"


def candidate_alignment_path(round_dir: Path, candidate_id: str) -> Path:
    preferred = round_dir / "lyric_alignment" / candidate_id / "lyric_alignment.json"
    if preferred.exists():
        return preferred
    fallback = round_dir / f"{candidate_id}.lyric_alignment.json"
    return fallback


def export_candidate(
    *,
    run_root: Path,
    round_dir: Path,
    candidate: dict[str, Any],
    reference_lines: tuple[LyricLine, ...],
    out_root: Path,
) -> dict[str, Any]:
    candidate_id = str(candidate.get("candidate_id", "candidate"))
    role = str(candidate.get("role", "unknown"))
    folder_name = safe_name(f"{run_root.name}__{round_dir.name}__{candidate_id}")
    out_dir = out_root / "candidates" / folder_name
    out_dir.mkdir(parents=True, exist_ok=True)

    wav_src = Path(str(candidate.get("wav", "")))
    if not wav_src.is_absolute():
        wav_src = Path.cwd() / wav_src
    wav_record = link_or_copy(wav_src, out_dir / "candidate.wav")

    generation_input_path = candidate_generation_input(round_dir, role)
    generation_input = load_json(generation_input_path) if generation_input_path.exists() else {}
    conditions = candidate.get("conditions") if isinstance(candidate.get("conditions"), dict) else {}
    if not conditions and isinstance(generation_input.get("conditions"), dict):
        conditions = generation_input["conditions"]

    alignment_path = candidate_alignment_path(round_dir, candidate_id)
    old_alignment = load_json(alignment_path) if alignment_path.exists() else {}
    transcript_text = str(old_alignment.get("transcript_text") or "")
    vocal_src = Path(str(old_alignment.get("demucs", {}).get("vocal_stem", "")))
    if vocal_src and not vocal_src.is_absolute():
        vocal_src = Path.cwd() / vocal_src
    vocal_record = link_or_copy(vocal_src, out_dir / "vocal_no_bgm.wav") if str(vocal_src) else {
        "src": "",
        "dst": str(out_dir / "vocal_no_bgm.wav"),
        "ok": False,
        "method": "missing",
    }

    target_lines = lyric_lines_from_ace_lyrics(
        str(conditions.get("lyrics", "")),
        reference_lines=reference_lines,
    )
    new_alignment = score_text_alignment(target_lines, transcript_text)

    input_payload = {
        "run_root": str(run_root),
        "round": round_dir.name,
        "candidate_id": candidate_id,
        "role": role,
        "candidate_index": candidate.get("candidate_index"),
        "seed": candidate.get("seed"),
        "source_wav": str(wav_src),
        "generation_input_path": str(generation_input_path),
        "generation_input": generation_input,
        "candidate_conditions": conditions,
    }
    write_json(out_dir / "input.json", input_payload)
    (out_dir / "transcript.txt").write_text(transcript_text + "\n", encoding="utf-8")
    write_json(
        out_dir / "alignment_detail.json",
        {
            "candidate_folder": str(out_dir),
            "files": {
                "candidate_wav": wav_record,
                "vocal_no_bgm_wav": vocal_record,
                "input_json": str(out_dir / "input.json"),
                "transcript_txt": str(out_dir / "transcript.txt"),
                "alignment_detail_json": str(out_dir / "alignment_detail.json"),
            },
            "target_source": "candidate.conditions.lyrics parsed with plan lyric reference when readings match",
            "target_lines": [asdict(line) for line in target_lines],
            "transcript_text": transcript_text,
            "new_alignment": new_alignment,
            "old_alignment": old_alignment.get("alignment", {}),
            "old_alignment_report_path": str(alignment_path),
            "old_objective_vocal": candidate.get("objective", {}).get("vocal", {}),
        },
    )
    (out_dir / "README.md").write_text(
        "\n".join(
            [
                f"# {folder_name}",
                "",
                "- `candidate.wav`: generated full mix.",
                "- `input.json`: candidate-specific generation input and ACE conditions.",
                "- `vocal_no_bgm.wav`: saved Demucs vocal stem, hardlinked/copied from the loop evidence.",
                "- `transcript.txt`: saved faster-whisper transcript.",
                "- `alignment_detail.json`: current detailed soft-alignment evidence.",
                "",
                f"New lyric_adherence: `{new_alignment['lyric_adherence']}`",
                f"Raw similarity: `{new_alignment['raw_similarity']}`",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    return {
        "folder": str(out_dir),
        "run": run_root.name,
        "round": round_dir.name,
        "candidate_id": candidate_id,
        "role": role,
        "wav_ok": wav_record["ok"],
        "vocal_ok": vocal_record["ok"],
        "transcript_nonempty": bool(transcript_text),
        "new_lyric_adherence": new_alignment["lyric_adherence"],
        "new_raw_similarity": new_alignment["raw_similarity"],
        "old_lyric_adherence": candidate.get("objective", {}).get("vocal", {}).get("lyric_adherence"),
        "old_raw_similarity": candidate.get("objective", {}).get("vocal", {}).get("alignment_raw_similarity"),
    }


def export_run(run_root: Path, out_root: Path) -> list[dict[str, Any]]:
    reference_lines = lyric_lines_from_plan(run_root / "plan.json")
    rows: list[dict[str, Any]] = []
    for scores_path in sorted(run_root.glob("round_*/step5.1_objective_scores.json")):
        round_dir = scores_path.parent
        payload = load_json(scores_path)
        for candidate in payload.get("scores", []):
            if isinstance(candidate, dict):
                rows.append(
                    export_candidate(
                        run_root=run_root,
                        round_dir=round_dir,
                        candidate=candidate,
                        reference_lines=reference_lines,
                        out_root=out_root,
                    )
                )
    return rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export detailed lyric-alignment audit folders from saved loops.")
    parser.add_argument("--run-root", type=Path, action="append", help="Loop root to export. Defaults to the three clean long-loop roots.")
    parser.add_argument("--output-root", type=Path, default=Path("outputs/lyric_alignment_audit"))
    parser.add_argument("--label", default="")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    label = safe_name(args.label) if args.label else f"clean_long_loops_{timestamp}"
    out_root = args.output_root / label
    out_root.mkdir(parents=True, exist_ok=True)
    run_roots = tuple(args.run_root or DEFAULT_RUN_ROOTS)
    rows: list[dict[str, Any]] = []
    for run_root in run_roots:
        if not run_root.exists():
            rows.append({"run": str(run_root), "error": "missing_run_root"})
            continue
        rows.extend(export_run(run_root, out_root))
    manifest = {
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
        "output_root": str(out_root),
        "run_roots": [str(path) for path in run_roots],
        "candidate_count": len([row for row in rows if "candidate_id" in row]),
        "rows": rows,
        "notes": [
            "No audio generation was run.",
            "No Demucs/Whisper inference was rerun; this export reuses saved loop-chain stems/transcripts.",
            "Files are hardlinked when possible, copied otherwise.",
        ],
    }
    write_json(out_root / "manifest.json", manifest)
    print(json.dumps(manifest, ensure_ascii=False, indent=2, default=json_default))


if __name__ == "__main__":
    main()
