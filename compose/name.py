"""Final anime-style track naming stage."""

from __future__ import annotations

import argparse
import json
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

try:
    from openai import OpenAI
except ModuleNotFoundError:  # pragma: no cover - env-dependent fallback.
    from compose.llm_client import OpenAI

from compose.plan import DEFAULT_ENDPOINT, DEFAULT_MODEL


@dataclass(frozen=True)
class TrackName:
    japanese_title: str
    romaji: str
    english_gloss: str
    rationale: str
    raw_response: str
    elapsed_sec: float


def extract_json(text: str) -> dict[str, Any]:
    fenced = re.findall(r"```json\s*(.*?)```", text, flags=re.DOTALL)
    candidates = fenced if fenced else re.findall(r"\{.*\}", text, flags=re.DOTALL)
    for candidate in candidates:
        try:
            return json.loads(candidate.strip())
        except json.JSONDecodeError:
            continue
    raise ValueError(f"could not parse JSON from naming output:\n{text}")


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text())


SYSTEM_PROMPT = """You name original fictional anime opening themes.
Return a short Japanese title with romaji and English gloss. Do not quote or reference real anime, songs, lyrics, artists, or characters."""


def build_name_prompt(
    brief: dict[str, Any],
    plan: dict[str, Any],
    final_objective: dict[str, Any],
    final_subjective: dict[str, Any] | None,
) -> str:
    compact_brief = {
        "title_working": brief.get("title_working"),
        "genre": brief.get("genre"),
        "tone": brief.get("tone"),
        "synopsis": brief.get("synopsis"),
        "emotional_arc_intended": brief.get("emotional_arc_intended"),
    }
    compact_plan = {
        "title": plan.get("title"),
        "target_emotion": plan.get("target_emotion"),
        "mode": plan.get("mode"),
        "tempo_range": plan.get("tempo_range"),
        "arc": plan.get("arc"),
        "instrumentation_hints": plan.get("instrumentation_hints"),
        "rationale": plan.get("rationale"),
    }
    compact_objective = {
        "objective_score": final_objective.get("objective_score"),
        "sub_scores": final_objective.get("sub_scores"),
        "features": {
            key: final_objective.get("features", {}).get(key)
            for key in ("tempo_bpm", "detected_key", "detected_mode", "segment_arousal")
        },
    }
    compact_subjective = (
        {
            "route": final_subjective.get("route"),
            "judge": final_subjective.get("judge"),
        }
        if final_subjective
        else {"note": "No subjective critique available."}
    )
    return f"""Name this finalized original anime opening theme.

BRIEF:
```json
{json.dumps(compact_brief, indent=2)}
```

MUSIC PLAN:
```json
{json.dumps(compact_plan, indent=2)}
```

FINAL OBJECTIVE REVIEW:
```json
{json.dumps(compact_objective, indent=2)}
```

FINAL SUBJECTIVE REVIEW:
```json
{json.dumps(compact_subjective, indent=2)}
```

Return ONLY compact JSON:
{{"japanese_title":"...","romaji":"...","english_gloss":"...","rationale":"one sentence tying name to story and music"}}"""


def name_track(
    brief: dict[str, Any],
    plan: dict[str, Any],
    final_objective: dict[str, Any],
    final_subjective: dict[str, Any] | None = None,
    endpoint: str = DEFAULT_ENDPOINT,
    model: str = DEFAULT_MODEL,
    max_tokens: int = 200,
) -> TrackName:
    client = OpenAI(base_url=endpoint, api_key="EMPTY")
    start = time.time()
    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": build_name_prompt(brief, plan, final_objective, final_subjective)},
        ],
        temperature=0,
        max_tokens=max_tokens,
    )
    elapsed = time.time() - start
    raw = response.choices[0].message.content or ""
    parsed = extract_json(raw)
    return TrackName(
        japanese_title=str(parsed["japanese_title"]),
        romaji=str(parsed["romaji"]),
        english_gloss=str(parsed["english_gloss"]),
        rationale=str(parsed["rationale"]),
        raw_response=raw,
        elapsed_sec=round(elapsed, 3),
    )


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Name a finalized anime OP track with local Qwen.")
    parser.add_argument("--brief-json", type=Path, required=True)
    parser.add_argument("--plan-json", type=Path, required=True)
    parser.add_argument("--objective-json", type=Path, required=True)
    parser.add_argument("--subjective-json", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--endpoint", default=DEFAULT_ENDPOINT)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--max-tokens", type=int, default=300)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    name = name_track(
        brief=load_json(args.brief_json),
        plan=load_json(args.plan_json),
        final_objective=load_json(args.objective_json),
        final_subjective=load_json(args.subjective_json) if args.subjective_json else None,
        endpoint=args.endpoint,
        model=args.model,
        max_tokens=args.max_tokens,
    )
    payload = {
        "japanese_title": name.japanese_title,
        "romaji": name.romaji,
        "english_gloss": name.english_gloss,
        "rationale": name.rationale,
        "raw_response": name.raw_response,
        "elapsed_sec": name.elapsed_sec,
    }
    write_json(args.out, payload)
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
