"""Small public wrapper around the audio iterate loop."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

from evaluation.run_acestep_audio_loop import main as run_audio_loop_main


def run(argv: Sequence[str] | None = None) -> None:
    """Run the audio loop with CLI-style arguments."""
    run_audio_loop_main(list(argv) if argv is not None else None)


def run_brief(brief: str | Path, out: str | Path = "outputs", extra_args: Sequence[str] | None = None) -> None:
    """Convenience helper for launching a single brief."""
    args = ["--brief", str(brief), "--out", str(out)]
    if extra_args:
        args.extend(str(item) for item in extra_args)
    run(args)
