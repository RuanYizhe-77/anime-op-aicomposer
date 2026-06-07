"""Build a compact report evidence tree for high-freedom ACE loop outputs.

This is an offline organizer. It does not generate audio, score audio, or
modify the source loop-chain. It hardlinks/copies the already-saved selected
round WAVs, candidate inputs, and radar plots into a report-friendly layout.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import time
from pathlib import Path
from typing import Any


DEFAULT_OUTPUT_PREFIX = "outputs/report_audio_evidence_highfreedom"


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


def unique_output_root(prefix: str) -> Path:
    stamp = time.strftime("%Y%m%d_%H%M%S")
    base = Path(f"{prefix}_{stamp}")
    if not base.exists():
        return base
    for idx in range(1, 1000):
        candidate = Path(f"{prefix}_{stamp}_{idx:03d}")
        if not candidate.exists():
            return candidate
    raise RuntimeError(f"could not allocate unique output root for {prefix}")


def discover_completed_runs() -> list[Path]:
    patterns = (
        "loops_highfree*/*/*/run_summary.json",
        "loops_minimal_v1_sft_thinking/*/*/run_summary.json",
        "loops_selector_refactor_split/*/*/run_summary.json",
    )
    roots: set[Path] = set()
    for pattern in patterns:
        roots.update(path.parent for path in Path("outputs").glob(pattern))
    return sorted(
        path
        for path in roots
        if path.is_dir()
        and ((path / "step6.1_final_OP.wav").exists() or (path / "final" / "candidate.wav").exists())
        and any(path.glob("round_*/step5.3_selected.json"))
    )


def discover_incomplete_runs(completed: set[Path]) -> list[Path]:
    candidates: list[Path] = []
    for path in sorted(Path("outputs").glob("loops_highfree*/*/*")):
        if not path.is_dir() or path.resolve() in completed:
            continue
        if (path / "config.json").exists() or any(path.glob("round_*/step5.3_selected.json")):
            candidates.append(path)
    return candidates


def brief_slug(config: dict[str, Any], run_summary: dict[str, Any], run_root: Path) -> str:
    brief_path = config.get("brief")
    if brief_path:
        return Path(str(brief_path)).stem
    if (run_root / "brief.json").exists():
        brief = load_json(run_root / "brief.json")
        for key in ("slug", "brief_id", "id"):
            if brief.get(key):
                return safe_name(str(brief[key]))
    run_id = str(run_summary.get("run_id") or run_root.name)
    match = re.match(r"(.+)_20\d{6}_\d{6}$", run_id)
    return safe_name(match.group(1) if match else run_id)


def generation_mode(config: dict[str, Any]) -> str:
    variant = str(config.get("ace_model_variant") or "unknown").lower()
    thinking = bool(config.get("ace_thinking"))
    return f"{variant}_{'thinking' if thinking else 'direct'}"


def loop_folder_name(run_root: Path, config: dict[str, Any], run_summary: dict[str, Any]) -> str:
    slug = brief_slug(config, run_summary, run_root)
    mode = generation_mode(config)
    seed = config.get("seed", "unknown")
    return safe_name(f"{slug}__{mode}__seed_{seed}__{run_root.name}")


def candidate_input_path(round_dir: Path, role: str) -> Path:
    if role == "mutation":
        return round_dir / "mutation_generation" / "input.json"
    return round_dir / "base_generation" / "input.json"


def candidate_wav_path(round_dir: Path, candidate: dict[str, Any]) -> Path | None:
    wav = source_path(str(candidate.get("wav") or ""))
    if wav and wav.exists():
        return wav
    role = str(candidate.get("role") or "base")
    index = int(candidate.get("candidate_index") or 0)
    fallback = round_dir / f"{role}_generation" / f"candidate_{index:02d}.wav"
    return fallback if fallback.exists() else wav


def candidate_score_row(
    *,
    run_root: Path,
    round_num: int,
    candidate: dict[str, Any],
    selected_candidate_id: str | None,
    elite_wav: str | None,
) -> dict[str, Any]:
    obj = candidate.get("objective", {}) if isinstance(candidate.get("objective"), dict) else {}
    vocal = obj.get("vocal", {}) if isinstance(obj.get("vocal"), dict) else {}
    arc = obj.get("arc", {}) if isinstance(obj.get("arc"), dict) else {}
    hook = obj.get("hook", {}) if isinstance(obj.get("hook"), dict) else {}
    congruence = obj.get("congruence", {}) if isinstance(obj.get("congruence"), dict) else {}
    soundness = obj.get("soundness", {}) if isinstance(obj.get("soundness"), dict) else {}
    candidate_id = str(candidate.get("candidate_id") or "candidate")
    wav = str(candidate.get("wav") or "")
    return {
        "run_id": run_root.name,
        "round": round_num,
        "candidate_id": candidate_id,
        "role": candidate.get("role"),
        "candidate_index": candidate.get("candidate_index"),
        "candidate_seed": candidate.get("seed"),
        "wav": wav,
        "objective_score": obj.get("objective_score"),
        "arc": arc.get("score"),
        "hook": hook.get("score"),
        "congruence": congruence.get("score"),
        "soundness": soundness.get("score"),
        "prosody": vocal.get("prosody"),
        "lyric_adherence": vocal.get("lyric_adherence"),
        "alignment_raw_similarity": vocal.get("alignment_raw_similarity"),
        "alignment_char_similarity": vocal.get("alignment_char_similarity"),
        "alignment_mora_similarity": vocal.get("alignment_mora_similarity"),
        "alignment_line_coverage": vocal.get("alignment_line_coverage"),
        "alignment_anchor_phrase_coverage": vocal.get("alignment_anchor_phrase_coverage"),
        "alignment_transcript_precision": vocal.get("alignment_transcript_precision"),
        "chorus_is_peak": arc.get("chorus_is_peak"),
        "desk_reject": vocal.get("desk_reject") or candidate.get("decision", {}).get("desk_reject"),
        "selected_this_round": candidate_id == selected_candidate_id,
        "elite_after_round": bool(elite_wav and wav == elite_wav),
        "decision_passed": candidate.get("decision", {}).get("passed"),
        "decision_threshold": candidate.get("decision", {}).get("threshold"),
    }


def export_round_selected(
    *,
    run_root: Path,
    round_dir: Path,
    export_dir: Path,
    selected: dict[str, Any],
    selection_payload: dict[str, Any],
    folder_name: str,
    final_mode: bool = False,
) -> dict[str, Any]:
    candidate_id = str(selected.get("candidate_id") or "candidate")
    role = str(selected.get("role") or "unknown")
    round_num = int(selection_payload.get("round", round_dir.name.split("_")[-1]))
    candidate_dir = export_dir / folder_name
    candidate_dir.mkdir(parents=True, exist_ok=True)

    wav_name = f"{candidate_id}.wav"
    wav_record = link_or_copy(candidate_wav_path(round_dir, selected), candidate_dir / wav_name)

    generation_input_src = candidate_input_path(round_dir, role)
    generation_input = load_json(generation_input_src) if generation_input_src.exists() else None
    input_payload = {
        "source_run_dir": repo_relative(run_root),
        "source_round_dir": repo_relative(round_dir),
        "round": round_num,
        "candidate_id": candidate_id,
        "role": role,
        "candidate_index": selected.get("candidate_index"),
        "candidate_seed": selected.get("seed"),
        "source_wav": selected.get("wav"),
        "generation_input_source": repo_relative(generation_input_src),
        "generation_input": generation_input,
        "candidate_conditions": selected.get("conditions"),
        "candidate_score": candidate_score_row(
            run_root=run_root,
            round_num=round_num,
            candidate=selected,
            selected_candidate_id=candidate_id,
            elite_wav=str(selection_payload.get("elite_wav") or ""),
        ),
        "selected_json_source": repo_relative(round_dir / "step5.3_selected.json"),
        "final_selected_folder": final_mode,
    }
    input_name = f"{candidate_id}.input.json"
    write_json(candidate_dir / input_name, input_payload)

    radar_png_src = source_path(selection_payload.get("radar", {}).get("png") if isinstance(selection_payload.get("radar"), dict) else None)
    if radar_png_src is None:
        radar_png_src = round_dir / "step5.2_review_radar.png"
    radar_svg_src = source_path(selection_payload.get("radar", {}).get("svg") if isinstance(selection_payload.get("radar"), dict) else None)
    if radar_svg_src is None:
        radar_svg_src = round_dir / "step5.2_review_radar.svg"
    radar_png_record = link_or_copy(radar_png_src, candidate_dir / "review_hexagon.png")
    radar_svg_record = link_or_copy(radar_svg_src, candidate_dir / "review_hexagon.svg")

    objective_src = round_dir / "step5.1_objective_scores.json"
    selected_src = round_dir / "step5.3_selected.json"
    lyric_src = round_dir / "step5.4_lyric_alignment.json"
    objective_record = link_or_copy(objective_src, candidate_dir / "round_objective_scores.json")
    selected_record = link_or_copy(selected_src, candidate_dir / "round_selected.json")
    lyric_record = link_or_copy(lyric_src, candidate_dir / "round_lyric_alignment.json")

    return {
        "folder": repo_relative(candidate_dir),
        "round": round_num,
        "candidate_id": candidate_id,
        "role": role,
        "wav": wav_record,
        "input_json": repo_relative(candidate_dir / input_name),
        "radar_png": radar_png_record,
        "radar_svg": radar_svg_record,
        "round_objective_scores": objective_record,
        "round_selected_json": selected_record,
        "round_lyric_alignment": lyric_record,
    }


def export_context_files(run_root: Path, export_dir: Path) -> dict[str, Any]:
    context: dict[str, Any] = {}
    for name in (
        "brief.json",
        "plan.json",
        "plan_raw.json",
        "initial_ace_conditions.json",
        "config.json",
        "run_summary.json",
        "objective_curve.json",
        "CHAIN.md",
        "step6.3_loop_curve.png",
        "step6.3_loop_curve.svg",
    ):
        record = link_or_copy(run_root / name, export_dir / name)
        if record["ok"]:
            context[name] = record
    for name in ("candidate.wav", "selected_candidate.json", "track_name.json"):
        record = link_or_copy(run_root / "final" / name, export_dir / "source_final" / name)
        if record["ok"]:
            context[f"final/{name}"] = record
    return context


def export_run(run_root: Path, out_root: Path) -> dict[str, Any]:
    config = load_json(run_root / "config.json") if (run_root / "config.json").exists() else {}
    run_summary = load_json(run_root / "run_summary.json")
    export_dir = out_root / loop_folder_name(run_root, config, run_summary)
    export_dir.mkdir(parents=True, exist_ok=True)

    context_records = export_context_files(run_root, export_dir)
    candidate_rows: list[dict[str, Any]] = []
    round_exports: list[dict[str, Any]] = []

    for scores_path in sorted(run_root.glob("round_*/step5.1_objective_scores.json")):
        round_dir = scores_path.parent
        round_num = int(round_dir.name.split("_")[-1])
        selection_path = round_dir / "step5.3_selected.json"
        selection_payload = load_json(selection_path) if selection_path.exists() else {}
        selected = selection_payload.get("selected_candidate") if isinstance(selection_payload.get("selected_candidate"), dict) else {}
        selected_id = str(selected.get("candidate_id")) if selected else None
        elite_wav = str(selection_payload.get("elite_wav") or "")
        scores_payload = load_json(scores_path)
        for candidate in scores_payload.get("scores", []):
            if isinstance(candidate, dict):
                candidate_rows.append(
                    candidate_score_row(
                        run_root=run_root,
                        round_num=round_num,
                        candidate=candidate,
                        selected_candidate_id=selected_id,
                        elite_wav=elite_wav,
                    )
                )
        if selected:
            folder = f"round_{round_num:02d}_selected_{safe_name(str(selected.get('candidate_id') or 'candidate'))}"
            round_exports.append(
                export_round_selected(
                    run_root=run_root,
                    round_dir=round_dir,
                    export_dir=export_dir,
                    selected=selected,
                    selection_payload=selection_payload,
                    folder_name=folder,
                )
            )

    final_selected = load_json(run_root / "final" / "selected_candidate.json") if (run_root / "final" / "selected_candidate.json").exists() else None
    selected_round = run_summary.get("selected_round")
    final_export = None
    if isinstance(final_selected, dict) and selected_round is not None:
        round_dir = run_root / f"round_{int(selected_round):02d}"
        selection_path = round_dir / "step5.3_selected.json"
        selection_payload = load_json(selection_path) if selection_path.exists() else {"round": int(selected_round)}
        folder = f"final_selected_round_{int(selected_round):02d}_{safe_name(str(final_selected.get('candidate_id') or 'candidate'))}"
        final_export = export_round_selected(
            run_root=run_root,
            round_dir=round_dir,
            export_dir=export_dir,
            selected=final_selected,
            selection_payload=selection_payload,
            folder_name=folder,
            final_mode=True,
        )
        final_wav_record = link_or_copy(run_root / "final" / "candidate.wav", Path(final_export["folder"]) / f"FINAL_{final_selected.get('candidate_id', 'candidate')}.wav")
        final_export["final_wav"] = final_wav_record

    for row in candidate_rows:
        if final_selected and row["round"] == selected_round and row["candidate_id"] == final_selected.get("candidate_id"):
            row["final_selected"] = True
        else:
            row["final_selected"] = False

    summary = {
        "source_run_dir": repo_relative(run_root),
        "export_dir": repo_relative(export_dir),
        "brief_slug": brief_slug(config, run_summary, run_root),
        "brief_title_jp": (load_json(run_root / "brief.json").get("title_jp") if (run_root / "brief.json").exists() else None),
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
        "context_files": context_records,
        "round_selected_exports": round_exports,
        "final_selected_export": final_export,
        "candidate_scores": candidate_rows,
    }
    write_json(export_dir / "candidate_scores_summary.json", summary)
    write_readme(export_dir, summary)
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
    }


def write_readme(export_dir: Path, summary: dict[str, Any]) -> None:
    lines = [
        f"# {summary['brief_slug']} / {summary['generation_mode']} / seed {summary['loop_seed']}",
        "",
        f"- Source loop: `{summary['source_run_dir']}`",
        f"- Final selected round: `{summary['selected_round']}`",
        f"- Elite objective: `{summary['elite_objective_score']}`",
        "- `candidate_scores_summary.json`: all candidates from all rounds, including objective axes and lyric-adherence.",
        "- `round_NN_selected_*`: the candidate selected at that loop round, with WAV, input JSON, and six-axis radar.",
        "- `final_selected_round_NN_*`: the final elite chosen for the report case.",
        "- `source_final/`: direct copy/hardlink of the original loop final files.",
        "",
    ]
    export_dir.joinpath("README.md").write_text("\n".join(lines), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_roots", nargs="*", type=Path, help="Specific completed high-freedom run dirs to export.")
    parser.add_argument("--output-root", type=Path, default=None, help="Destination root. Default uses timestamp.")
    parser.add_argument(
        "--include-incomplete",
        action="store_true",
        help="Record incomplete high-freedom run directories in manifest only. Completed exports are unchanged.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_roots = [path for path in args.run_roots if path.is_dir()]
    if not run_roots:
        run_roots = discover_completed_runs()
    run_roots = sorted(dict.fromkeys(path.resolve() for path in run_roots))
    completed_set = {path if path.is_absolute() else path.resolve() for path in run_roots}
    out_root = args.output_root or unique_output_root(DEFAULT_OUTPUT_PREFIX)
    out_root.mkdir(parents=True, exist_ok=False)

    exports: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    for run_root in run_roots:
        try:
            exports.append(export_run(run_root, out_root))
        except Exception as exc:  # pragma: no cover - evidence script should continue on one bad run.
            errors.append({"run_root": repo_relative(run_root), "error": repr(exc)})

    incomplete = []
    if args.include_incomplete:
        for path in discover_incomplete_runs(completed_set):
            incomplete.append({"source_run_dir": repo_relative(path), "reason": "missing run_summary.json"})

    manifest = {
        "created_at_jst": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
        "output_root": repo_relative(out_root),
        "exported_loop_count": len(exports),
        "exported_candidate_count": sum(int(item["candidate_count"]) for item in exports),
        "exported_round_selected_count": sum(int(item["round_count"]) for item in exports),
        "exports": exports,
        "skipped_incomplete_runs": incomplete,
        "errors": errors,
    }
    write_json(out_root / "manifest.json", manifest)
    print(json.dumps(manifest, ensure_ascii=False, indent=2, default=str))


if __name__ == "__main__":
    main()
