"""Report-only subjective top-3 export helpers for ACE loop evidence."""

from __future__ import annotations

import json
import os
import re
import shutil
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", "/tmp/aicomposer_matplotlib")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")


def safe_name(value: str) -> str:
    text = value.strip()
    text = re.sub(r"[^A-Za-z0-9_.+-]+", "_", text)
    text = re.sub(r"_+", "_", text)
    return text.strip("_") or "unknown"


def repo_relative(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(Path.cwd().resolve()))
    except ValueError:
        return str(path)


def source_path(value: str | None) -> Path | None:
    if not value:
        return None
    path = Path(value)
    if not path.is_absolute():
        path = Path.cwd() / path
    return path


def link_or_copy(src: Path | None, dst: Path) -> dict[str, Any]:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if src is None:
        return {"ok": False, "method": "missing", "src": "", "dst": repo_relative(dst)}
    if not src.exists():
        return {"ok": False, "method": "missing", "src": repo_relative(src), "dst": repo_relative(dst)}
    if dst.exists():
        dst.unlink()
    try:
        os.link(src, dst)
        method = "hardlink"
    except OSError:
        shutil.copy2(src, dst)
        method = "copy"
    return {"ok": True, "method": method, "src": repo_relative(src), "dst": repo_relative(dst)}


def candidate_input_path(round_dir: Path, role: str) -> Path:
    if role == "mutation":
        return round_dir / "mutation_generation" / "input.json"
    return round_dir / "base_generation" / "input.json"


def candidate_wav_path(round_dir: Path, candidate: dict[str, Any]) -> Path | None:
    wav = source_path(str(candidate.get("wav") or ""))
    if wav and wav.exists():
        return wav
    role = str(candidate.get("role") or "base")
    try:
        index = int(candidate.get("candidate_index") or 0)
    except (TypeError, ValueError):
        index = 0
    fallback = round_dir / f"{role}_generation" / f"candidate_{index:02d}.wav"
    return fallback if fallback.exists() else wav


def collect_round_records(run_dir: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for selection_path in sorted(run_dir.glob("round_*/step5.3_selected.json")):
        try:
            record = load_json(selection_path)
        except Exception:
            continue
        record.setdefault("round_dir", str(selection_path.parent))
        record.setdefault("round", int(selection_path.parent.name.split("_")[-1]))
        records.append(record)
    return records


def as_float(value: Any, default: float = -1.0) -> float:
    try:
        if value is None:
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


def selected_lyric_adherence(record: dict[str, Any]) -> float:
    selected = record.get("selected_candidate")
    if not isinstance(selected, dict):
        return -1.0
    vocal = selected.get("objective", {}).get("vocal", {})
    if not isinstance(vocal, dict):
        return -1.0
    return as_float(vocal.get("lyric_adherence"))


def legal_selected_record(record: dict[str, Any]) -> tuple[bool, list[str]]:
    reasons: list[str] = []
    selected = record.get("selected_candidate")
    if not isinstance(selected, dict):
        reasons.append("missing selected_candidate")
        return False, reasons
    if bool(record.get("selected_for_revision_only")):
        reasons.append("selected_for_revision_only")
    if bool(record.get("all_candidates_desk_rejected")):
        reasons.append("all_candidates_desk_rejected")
    if as_float(record.get("valid_candidate_count"), 0.0) <= 0:
        reasons.append("valid_candidate_count <= 0")
    decision = selected.get("decision", {}) if isinstance(selected.get("decision"), dict) else {}
    if bool(decision.get("revision_only")):
        reasons.append("candidate revision_only")
    if bool(decision.get("desk_reject")):
        reasons.append("candidate decision desk_reject")
    vocal = selected.get("objective", {}).get("vocal", {})
    if isinstance(vocal, dict) and bool(vocal.get("desk_reject")):
        reasons.append("candidate vocal desk_reject")
    if as_float(selected.get("objective", {}).get("objective_score")) < 0:
        reasons.append("objective_score missing")
    return not reasons, reasons


def subjective_sort_key(record: dict[str, Any]) -> tuple[float, float, float, float, int]:
    return (
        as_float(record.get("subjective_score")),
        as_float(record.get("reported_score")),
        as_float(record.get("selected_objective_score")),
        selected_lyric_adherence(record),
        int(as_float(record.get("round"), 0.0)),
    )


def build_subjective_top3(records: list[dict[str, Any]], limit: int = 3) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    legal: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    for record in records:
        ok, reasons = legal_selected_record(record)
        selected = record.get("selected_candidate") if isinstance(record.get("selected_candidate"), dict) else {}
        row = {
            "round": record.get("round"),
            "candidate_id": selected.get("candidate_id"),
            "role": selected.get("role"),
            "subjective_score": record.get("subjective_score"),
            "reported_score": record.get("reported_score"),
            "selected_objective_score": record.get("selected_objective_score"),
            "lyric_adherence": selected_lyric_adherence(record),
            "legal": ok,
            "reasons": reasons,
        }
        if ok:
            legal.append(record)
        else:
            rejected.append(row)
    ranked = sorted(legal, key=subjective_sort_key, reverse=True)[:limit]
    entries: list[dict[str, Any]] = []
    for idx, record in enumerate(ranked, start=1):
        selected = record["selected_candidate"]
        entries.append(
            {
                "rank": idx,
                "round": int(record.get("round", 0)),
                "candidate_id": selected.get("candidate_id"),
                "role": selected.get("role"),
                "candidate_index": selected.get("candidate_index"),
                "candidate_seed": selected.get("seed"),
                "wav": selected.get("wav"),
                "subjective_score": record.get("subjective_score"),
                "reported_score": record.get("reported_score"),
                "input_fit_score": record.get("input_fit_score"),
                "qwen_listener_score": record.get("qwen_listener_score"),
                "selected_objective_score": record.get("selected_objective_score"),
                "selected_arc_score": record.get("selected_arc_score"),
                "selected_chorus_is_peak": record.get("selected_chorus_is_peak"),
                "lyric_adherence": selected_lyric_adherence(record),
                "subjective_confidence": record.get("subjective_confidence"),
                "round_dir": record.get("round_dir"),
                "selection_json": str(Path(str(record.get("round_dir", ""))) / "step5.3_selected.json"),
                "selection_policy": "report_only_subjective_top3_from_legal_round_selected",
            }
        )
    return entries, rejected


def plot_score_trends(records: list[dict[str, Any]], png: Path, svg: Path) -> dict[str, Any]:
    completed = [record for record in records if record.get("selected_candidate")]
    rounds = [int(record.get("round", idx)) for idx, record in enumerate(completed)]
    if not rounds:
        return {
            "png": {"ok": False, "method": "missing", "src": "", "dst": repo_relative(png)},
            "svg": {"ok": False, "method": "missing", "src": "", "dst": repo_relative(svg)},
        }
    fig, ax = plt.subplots(figsize=(8.2, 4.6))
    series = [
        ("objective", [as_float(record.get("selected_objective_score"), float("nan")) for record in completed], "#1f77b4", "o"),
        ("subjective", [as_float(record.get("subjective_score"), float("nan")) for record in completed], "#d62728", "s"),
        ("reported", [as_float(record.get("reported_score"), float("nan")) for record in completed], "#2ca02c", "^"),
        ("lyric", [selected_lyric_adherence(record) for record in completed], "#9467bd", "D"),
    ]
    for label, values, color, marker in series:
        ax.plot(rounds, values, marker=marker, linewidth=1.8, label=label, color=color)
    ax.set_xlabel("round")
    ax.set_ylabel("score")
    ax.set_ylim(0, 1)
    ax.set_title("Selected Candidate Score Trends")
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8)
    png.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(png, dpi=160)
    fig.savefig(svg)
    plt.close(fig)
    return {
        "png": {"ok": True, "method": "generated", "src": "", "dst": repo_relative(png)},
        "svg": {"ok": True, "method": "generated", "src": "", "dst": repo_relative(svg)},
    }


def export_subjective_top3_artifacts(
    *,
    run_dir: Path,
    records: list[dict[str, Any]] | None = None,
    artifact_dir: Path | None = None,
    top3_json_path: Path | None = None,
    trends_prefix: Path | None = None,
    limit: int = 3,
) -> dict[str, Any]:
    records = records if records is not None else collect_round_records(run_dir)
    artifact_dir = artifact_dir or run_dir / "final_subjective_top3"
    top3_json_path = top3_json_path or run_dir / "step6.4_subjective_top3.json"
    trends_prefix = trends_prefix or run_dir / "step6.5_score_trends"
    artifact_dir.mkdir(parents=True, exist_ok=True)

    top_entries, rejected = build_subjective_top3(records, limit=limit)
    exported_entries: list[dict[str, Any]] = []
    for entry in top_entries:
        round_num = int(entry["round"])
        round_dir = Path(str(entry.get("round_dir") or run_dir / f"round_{round_num:02d}"))
        selected_path = round_dir / "step5.3_selected.json"
        selection_payload = load_json(selected_path) if selected_path.exists() else {}
        selected = selection_payload.get("selected_candidate")
        if not isinstance(selected, dict):
            continue
        candidate_id = safe_name(str(selected.get("candidate_id") or "candidate"))
        stem = f"rank_{entry['rank']:02d}_round_{round_num:02d}_{candidate_id}"
        role = str(selected.get("role") or "base")

        wav_record = link_or_copy(candidate_wav_path(round_dir, selected), artifact_dir / f"{stem}.wav")
        generation_input_src = candidate_input_path(round_dir, role)
        generation_input = load_json(generation_input_src) if generation_input_src.exists() else None
        input_path = artifact_dir / f"{stem}.input.json"
        write_json(
            input_path,
            {
                "source_run_dir": repo_relative(run_dir),
                "source_round_dir": repo_relative(round_dir),
                "round": round_num,
                "rank": entry["rank"],
                "candidate_id": selected.get("candidate_id"),
                "role": role,
                "generation_input_source": repo_relative(generation_input_src),
                "generation_input": generation_input,
                "candidate_conditions": selected.get("conditions"),
                "scores": entry,
                "selection_json_source": repo_relative(selected_path),
            },
        )
        selected_json_path = artifact_dir / f"{stem}.selected.json"
        write_json(selected_json_path, selection_payload)
        radar_png = link_or_copy(round_dir / "step5.2_review_radar.png", artifact_dir / f"{stem}.review_radar.png")
        radar_svg = link_or_copy(round_dir / "step5.2_review_radar.svg", artifact_dir / f"{stem}.review_radar.svg")
        exported_entry = {
            **entry,
            "wav_export": wav_record,
            "input_json": repo_relative(input_path),
            "selected_json": repo_relative(selected_json_path),
            "radar_png": radar_png,
            "radar_svg": radar_svg,
        }
        exported_entries.append(exported_entry)

    trends = plot_score_trends(records, trends_prefix.with_suffix(".png"), trends_prefix.with_suffix(".svg"))
    summary = {
        "source_run_dir": repo_relative(run_dir),
        "artifact_dir": repo_relative(artifact_dir),
        "selection_policy": "report_only_subjective_top3_from_legal_round_selected",
        "legal_filter": [
            "selected_for_revision_only == false",
            "all_candidates_desk_rejected == false",
            "valid_candidate_count > 0",
            "selected_candidate.decision.revision_only != true",
            "selected_candidate objective vocal desk_reject != true",
        ],
        "sort_order": [
            "subjective_score desc",
            "reported_score desc",
            "selected_objective_score desc",
            "lyric_adherence desc",
            "round desc",
        ],
        "top3": exported_entries,
        "rejected_round_selected": rejected,
        "score_trends": trends,
    }
    write_json(top3_json_path, summary)
    return summary
