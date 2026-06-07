"""Build a slim report evidence tree for high-freedom ACE loop outputs.

This exporter is intentionally smaller than
``export_highfreedom_report_evidence.py``. It keeps only:

- one loop-level score summary JSON;
- one source brief JSON;
- one loop trend PNG;
- one selected-candidate folder per round, each with one WAV, its input JSON, and the round radar;
- one final folder with the final WAV, its input JSON, and the selected-round radar.

It does not rescore, regenerate, or mutate source loop-chain files.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evaluation.export_highfreedom_report_evidence import (
    DEFAULT_OUTPUT_PREFIX as FULL_OUTPUT_PREFIX,
    brief_slug,
    candidate_input_path,
    candidate_score_row,
    candidate_wav_path,
    discover_completed_runs,
    generation_mode,
    link_or_copy,
    load_json,
    loop_folder_name,
    repo_relative,
    safe_name,
    unique_output_root,
    write_json,
)
from evaluation.report_subjective_top3 import export_subjective_top3_artifacts


DEFAULT_OUTPUT_PREFIX = f"{FULL_OUTPUT_PREFIX}_slim"


def candidate_input_payload(
    *,
    run_root: Path,
    round_dir: Path,
    round_num: int,
    candidate: dict[str, Any],
    selection_payload: dict[str, Any],
    final_mode: bool = False,
) -> dict[str, Any]:
    candidate_id = str(candidate.get("candidate_id") or "candidate")
    role = str(candidate.get("role") or "base")
    generation_input_src = candidate_input_path(round_dir, role)
    generation_input = load_json(generation_input_src) if generation_input_src.exists() else None
    elite_wav = str(selection_payload.get("elite_wav") or "")
    return {
        "source_run_dir": repo_relative(run_root),
        "source_round_dir": repo_relative(round_dir),
        "round": round_num,
        "candidate_id": candidate_id,
        "role": role,
        "candidate_index": candidate.get("candidate_index"),
        "candidate_seed": candidate.get("seed"),
        "generation_input_source": repo_relative(generation_input_src),
        "generation_input": generation_input,
        "candidate_conditions": candidate.get("conditions"),
        "candidate_score": candidate_score_row(
            run_root=run_root,
            round_num=round_num,
            candidate=candidate,
            selected_candidate_id=candidate_id,
            elite_wav=elite_wav,
        ),
        "final_selected_folder": final_mode,
    }


def export_candidate_folder(
    *,
    run_root: Path,
    export_dir: Path,
    round_dir: Path,
    round_num: int,
    candidate: dict[str, Any],
    selection_payload: dict[str, Any],
    folder_name: str,
    final_mode: bool = False,
) -> dict[str, Any]:
    candidate_id = safe_name(str(candidate.get("candidate_id") or "candidate"))
    candidate_dir = export_dir / folder_name
    candidate_dir.mkdir(parents=True, exist_ok=True)

    if final_mode:
        wav_src = run_root / "final" / "candidate.wav"
        wav_name = f"FINAL_{candidate_id}.wav"
    else:
        wav_src = candidate_wav_path(round_dir, candidate)
        wav_name = f"{candidate_id}.wav"
    wav_record = link_or_copy(wav_src, candidate_dir / wav_name)

    input_name = f"{candidate_id}.input.json"
    write_json(
        candidate_dir / input_name,
        candidate_input_payload(
            run_root=run_root,
            round_dir=round_dir,
            round_num=round_num,
            candidate=candidate,
            selection_payload=selection_payload,
            final_mode=final_mode,
        ),
    )

    radar_png = link_or_copy(round_dir / "step5.2_review_radar.png", candidate_dir / f"{candidate_id}.review_radar.png")
    radar_svg = link_or_copy(round_dir / "step5.2_review_radar.svg", candidate_dir / f"{candidate_id}.review_radar.svg")

    return {
        "folder": repo_relative(candidate_dir),
        "round": round_num,
        "candidate_id": candidate_id,
        "role": candidate.get("role"),
        "candidate_index": candidate.get("candidate_index"),
        "candidate_seed": candidate.get("seed"),
        "wav": wav_record,
        "input_json": repo_relative(candidate_dir / input_name),
        "radar_png": radar_png,
        "radar_svg": radar_svg,
        "final_selected_folder": final_mode,
    }


def round_candidate_rows(run_root: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for scores_path in sorted(run_root.glob("round_*/step5.1_objective_scores.json")):
        round_dir = scores_path.parent
        round_num = int(round_dir.name.split("_")[-1])
        selection_path = round_dir / "step5.3_selected.json"
        selection_payload = load_json(selection_path) if selection_path.exists() else {}
        selected = selection_payload.get("selected_candidate")
        selected_id = str(selected.get("candidate_id")) if isinstance(selected, dict) else None
        elite_wav = str(selection_payload.get("elite_wav") or "")
        scores_payload = load_json(scores_path)
        for candidate in scores_payload.get("scores", []):
            if isinstance(candidate, dict):
                rows.append(
                    candidate_score_row(
                        run_root=run_root,
                        round_num=round_num,
                        candidate=candidate,
                        selected_candidate_id=selected_id,
                        elite_wav=elite_wav,
                    )
                )
    return rows


def export_run(run_root: Path, out_root: Path) -> dict[str, Any]:
    config = load_json(run_root / "config.json") if (run_root / "config.json").exists() else {}
    run_summary = load_json(run_root / "run_summary.json")
    export_dir = out_root / loop_folder_name(run_root, config, run_summary)
    export_dir.mkdir(parents=True, exist_ok=True)

    curve_src = run_root / "step6.3_loop_curve.png"
    curve_record = link_or_copy(curve_src, export_dir / "loop_curve.png")
    brief_src = run_root / "brief.json"
    brief_record = link_or_copy(brief_src, export_dir / "brief.json") if brief_src.exists() else None
    subjective_top3 = export_subjective_top3_artifacts(
        run_dir=run_root,
        artifact_dir=export_dir / "subjective_top3",
        top3_json_path=export_dir / "subjective_top3.json",
        trends_prefix=export_dir / "score_trends",
    )

    candidate_rows = round_candidate_rows(run_root)
    round_exports: list[dict[str, Any]] = []
    for selection_path in sorted(run_root.glob("round_*/step5.3_selected.json")):
        round_dir = selection_path.parent
        round_num = int(round_dir.name.split("_")[-1])
        selection_payload = load_json(selection_path)
        selected = selection_payload.get("selected_candidate")
        if not isinstance(selected, dict):
            continue
        candidate_id = safe_name(str(selected.get("candidate_id") or "candidate"))
        folder = f"round_{round_num:02d}_selected_{candidate_id}"
        round_exports.append(
            export_candidate_folder(
                run_root=run_root,
                export_dir=export_dir,
                round_dir=round_dir,
                round_num=round_num,
                candidate=selected,
                selection_payload=selection_payload,
                folder_name=folder,
            )
        )

    final_selected = (
        load_json(run_root / "final" / "selected_candidate.json")
        if (run_root / "final" / "selected_candidate.json").exists()
        else None
    )
    selected_round = run_summary.get("selected_round")
    final_export = None
    if isinstance(final_selected, dict) and selected_round is not None:
        round_num = int(selected_round)
        round_dir = run_root / f"round_{round_num:02d}"
        selection_path = round_dir / "step5.3_selected.json"
        selection_payload = load_json(selection_path) if selection_path.exists() else {"round": round_num}
        candidate_id = safe_name(str(final_selected.get("candidate_id") or "candidate"))
        folder = f"final_round_{round_num:02d}_{candidate_id}"
        final_export = export_candidate_folder(
            run_root=run_root,
            export_dir=export_dir,
            round_dir=round_dir,
            round_num=round_num,
            candidate=final_selected,
            selection_payload=selection_payload,
            folder_name=folder,
            final_mode=True,
        )

    for row in candidate_rows:
        row["final_selected"] = bool(
            final_selected
            and row["round"] == selected_round
            and row["candidate_id"] == final_selected.get("candidate_id")
        )

    brief_title_jp = None
    if (run_root / "brief.json").exists():
        brief_title_jp = load_json(run_root / "brief.json").get("title_jp")

    summary = {
        "source_run_dir": repo_relative(run_root),
        "export_dir": repo_relative(export_dir),
        "brief_slug": brief_slug(config, run_summary, run_root),
        "brief_title_jp": brief_title_jp,
        "generation_mode": generation_mode(config),
        "loop_seed": config.get("seed"),
        "run_id": run_summary.get("run_id", run_root.name),
        "rounds": run_summary.get("rounds"),
        "selected_round": selected_round,
        "elite_objective_score": run_summary.get("elite_objective_score"),
        "elite_arc_score": run_summary.get("elite_arc_score"),
        "elite_chorus_is_peak": run_summary.get("elite_chorus_is_peak"),
        "objective_curve": run_summary.get("objective_curve"),
        "track_name": run_summary.get("track_name"),
        "brief_json": brief_record,
        "loop_curve_png": curve_record,
        "score_trends": subjective_top3.get("score_trends"),
        "subjective_top3": subjective_top3.get("top3", []),
        "subjective_top3_json": repo_relative(export_dir / "subjective_top3.json"),
        "subjective_top3_dir": repo_relative(export_dir / "subjective_top3"),
        "round_selected_exports": round_exports,
        "final_selected_export": final_export,
        "candidate_scores": candidate_rows,
    }
    write_json(export_dir / "score_summary.json", summary)
    return {
        "source_run_dir": repo_relative(run_root),
        "export_dir": repo_relative(export_dir),
        "brief_slug": summary["brief_slug"],
        "brief_title_jp": summary["brief_title_jp"],
        "generation_mode": summary["generation_mode"],
        "loop_seed": summary["loop_seed"],
        "run_id": summary["run_id"],
        "round_count": len(round_exports),
        "candidate_count": len(candidate_rows),
        "selected_round": selected_round,
        "elite_objective_score": summary["elite_objective_score"],
        "final_selected_folder": final_export["folder"] if final_export else None,
        "subjective_top3_count": len(summary["subjective_top3"]),
    }


def write_root_readme(out_root: Path, exports: list[dict[str, Any]], errors: list[dict[str, Any]]) -> None:
    lines = [
        "# High-Freedom Audio Evidence Slim Export",
        "",
        f"- Created: {time.strftime('%Y-%m-%d %H:%M:%S %Z')}",
        f"- Exported loops: {len(exports)}",
        f"- Exported selected-round folders: {sum(int(item['round_count']) for item in exports)}",
        f"- Exported candidate score rows: {sum(int(item['candidate_count']) for item in exports)}",
        "",
        "Each loop folder keeps `brief.json`, `score_summary.json`, `loop_curve.png`, `score_trends.png`, one folder per selected-round audio/input/radar, one `final_*` folder, and `subjective_top3/` with the top 3 legal selected rounds by subjective score.",
        "",
    ]
    for item in exports:
        lines.append(
            f"- `{Path(item['export_dir']).name}`: {item['generation_mode']}, seed {item['loop_seed']}, "
            f"final round {item['selected_round']}, objective {item['elite_objective_score']}"
        )
    if errors:
        lines.extend(["", "Errors:"])
        for item in errors:
            lines.append(f"- `{item['run_root']}`: {item['error']}")
    out_root.joinpath("README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_roots", nargs="*", type=Path, help="Specific completed high-freedom run dirs to export.")
    parser.add_argument("--output-root", type=Path, default=None, help="Destination root. Default uses timestamp.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_roots = [path for path in args.run_roots if path.is_dir()]
    if not run_roots:
        run_roots = discover_completed_runs()
    run_roots = sorted(dict.fromkeys(path.resolve() for path in run_roots))
    out_root = args.output_root or unique_output_root(DEFAULT_OUTPUT_PREFIX)
    out_root.mkdir(parents=True, exist_ok=False)

    exports: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    for run_root in run_roots:
        try:
            exports.append(export_run(run_root, out_root))
        except Exception as exc:  # pragma: no cover - evidence script should continue on one bad run.
            errors.append({"run_root": repo_relative(run_root), "error": repr(exc)})

    write_root_readme(out_root, exports, errors)
    print(
        json.dumps(
            {
                "created_at_jst": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
                "output_root": repo_relative(out_root),
                "exported_loop_count": len(exports),
                "exported_candidate_count": sum(int(item["candidate_count"]) for item in exports),
                "exported_round_selected_count": sum(int(item["round_count"]) for item in exports),
                "errors": errors,
            },
            ensure_ascii=False,
            indent=2,
            default=str,
        )
    )


if __name__ == "__main__":
    main()
