"""Advisory subjective review layer for AI Composer.

This layer is intentionally separate from `review.objective`: subjective output
can guide revisions, but it is not the hard verifier score.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import time
import wave
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
try:
    from openai import OpenAI
except ModuleNotFoundError:  # pragma: no cover - env-dependent fallback.
    from compose.llm_client import OpenAI


DEFAULT_ENDPOINT = "http://127.0.0.1:8000/v1"
DEFAULT_DIRECTOR_MODEL = "Qwen2.5-32B-Instruct"
_MODEL_DIR = Path(os.environ.get("MODEL_DIR", "models"))
DEFAULT_MUSICQA_MODEL_DIR = str(_MODEL_DIR / "models" / "Qwen2-Audio-7B-Instruct")
DEFAULT_HF_HOME = str(_MODEL_DIR / "hf_cache")
_MUSICQA_CACHE: dict[tuple[str, str | None], tuple[Any, Any, str]] = {}


@dataclass(frozen=True)
class MusicDescription:
    audio_path: str
    model_dir: str
    cuda_visible_devices: str | None
    device: str
    dtype: str
    sampling_rate: int
    load_elapsed_sec: float
    gen_elapsed_sec: float
    new_tokens: int
    tok_per_sec: float
    text: str


@dataclass(frozen=True)
class SubjectiveReview:
    route: str
    objective_feature_text: str
    musicqa_description: MusicDescription | None
    judge: dict[str, Any]
    raw_judge_text: str
    elapsed_sec: float
    advisory_only: bool = True


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text())


def extract_json(text: str) -> dict[str, Any]:
    fenced = re.findall(r"```json\s*(.*?)```", text, flags=re.DOTALL)
    candidates = fenced if fenced else re.findall(r"\{.*\}", text, flags=re.DOTALL)
    for candidate in candidates:
        try:
            return json.loads(candidate.strip())
        except json.JSONDecodeError:
            continue
    raise ValueError(f"could not parse JSON from judge output:\n{text}")


def objective_features_to_text(objective: dict[str, Any]) -> str:
    plan = objective["plan"]
    features = objective["features"]
    sub = objective["sub_scores"]
    target_arc = [round(float(x), 3) for x in plan["arc"]]
    realized_arc = [round(float(x), 3) for x in features["segment_arousal"]]
    density = [round(float(x), 3) for x in features["segment_note_density"]]
    rms = [round(float(x), 3) for x in features["segment_rms"]]
    compact_sub = {key: round(float(value), 3) for key, value in sub.items()}
    return (
        "A1 features: "
        f"target mode={plan['mode']}, detected={features['detected_key']} {features['detected_mode']}; "
        f"target tempo={plan['tempo_min']}-{plan['tempo_max']} BPM, detected={features['tempo_bpm']} BPM; "
        f"target_arc={target_arc}, realized_arc={realized_arc}; "
        f"density={density}, rms={rms}; "
        f"programs={features['program_numbers']}, drum_notes={features['drum_note_count']}; "
        f"notes={features['note_count']}, scale={round(float(features['pitch_in_scale_rate']), 3)}, "
        f"grid={round(float(features['rhythmic_grid_rate']), 3)}; "
        f"subscores={compact_sub}, score={objective['objective_score']}."
    )


def load_wav_mono(path: Path, target_sr: int = 16_000) -> np.ndarray:
    with wave.open(str(path), "rb") as handle:
        channels = handle.getnchannels()
        sample_width = handle.getsampwidth()
        sample_rate = handle.getframerate()
        frames = handle.getnframes()
        raw = handle.readframes(frames)

    if sample_width != 2:
        raise ValueError(f"only 16-bit PCM WAV is supported for music-QA smoke, got {sample_width} bytes")
    samples = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    if channels > 1:
        samples = samples.reshape(-1, channels).mean(axis=1)
    if sample_rate == target_sr:
        return samples.astype(np.float32)

    duration = samples.shape[0] / sample_rate
    target_len = max(1, int(round(duration * target_sr)))
    src_x = np.linspace(0.0, duration, num=samples.shape[0], endpoint=False)
    dst_x = np.linspace(0.0, duration, num=target_len, endpoint=False)
    return np.interp(dst_x, src_x, samples).astype(np.float32)


def describe_audio_with_qwen2_audio(
    audio_path: Path,
    model_dir: str = DEFAULT_MUSICQA_MODEL_DIR,
    max_new_tokens: int = 64,
    musicqa_gpu: str | None = None,
) -> MusicDescription:
    """Route A2: local Qwen2-Audio listens to rendered audio and captions it."""

    if musicqa_gpu is not None and "CUDA_VISIBLE_DEVICES" not in os.environ:
        os.environ["CUDA_VISIBLE_DEVICES"] = musicqa_gpu
    os.environ.setdefault("HF_HOME", DEFAULT_HF_HOME)
    os.environ.setdefault("HF_HUB_CACHE", f"{DEFAULT_HF_HOME}/hub")

    import torch
    from transformers import AutoProcessor, Qwen2AudioForConditionalGeneration

    audio = load_wav_mono(audio_path, target_sr=16_000)
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "audio", "audio": str(audio_path)},
                {
                    "type": "text",
                    "text": (
                        "Describe this music clip in one concise paragraph. "
                        "Mention mood, tempo/energy, instrumentation, and whether the energy changes over time."
                    ),
                },
            ],
        }
    ]
    start = time.time()
    cache_key = (model_dir, os.environ.get("CUDA_VISIBLE_DEVICES"))
    if cache_key in _MUSICQA_CACHE:
        processor, model, device_name = _MUSICQA_CACHE[cache_key]
        load_elapsed = 0.0
    else:
        processor = AutoProcessor.from_pretrained(model_dir)
        model = Qwen2AudioForConditionalGeneration.from_pretrained(
            model_dir,
            torch_dtype=torch.float16,
            attn_implementation="eager",
        ).to("cuda")
        model.eval()
        device_name = torch.cuda.get_device_name(0)
        _MUSICQA_CACHE[cache_key] = (processor, model, device_name)
    load_elapsed = time.time() - start

    text = processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
    inputs = processor(text=text, audio=audio, sampling_rate=16_000, return_tensors="pt", padding=True).to("cuda")
    input_len = inputs["input_ids"].shape[1]
    start = time.time()
    with torch.inference_mode():
        generated = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    gen_elapsed = time.time() - start
    generated = generated[:, input_len:]
    response = processor.batch_decode(generated, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]
    new_tokens = int(generated.shape[1])
    return MusicDescription(
        audio_path=str(audio_path),
        model_dir=model_dir,
        cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"),
        device=device_name,
        dtype="float16",
        sampling_rate=16_000,
        load_elapsed_sec=round(load_elapsed, 3),
        gen_elapsed_sec=round(gen_elapsed, 3),
        new_tokens=new_tokens,
        tok_per_sec=round(new_tokens / gen_elapsed, 3) if gen_elapsed else 0.0,
        text=response.strip(),
    )


def load_music_description(path: Path) -> MusicDescription:
    return MusicDescription(**load_json(path))


JUDGE_SYSTEM_PROMPT = """You are an anime opening music director.
Your job is to give advisory critique for a generated opening-theme candidate.
The deterministic objective reviewer is the hard verifier; do not replace its score.
Judge only whether the musical description seems to fit the intended story/music plan and suggest concrete, parameterized generator-control changes."""


FEW_SHOT_FALLBACK = """Style example: if plan=battle/heroic but description=BPM90 major flat acoustic, output JSON saying mood/arc/instrumentation mismatch, out_of_place major_issue, and put the highest-priority fix first:
"CONTROL_JSON: {\"axis\":\"arc_match\",\"priority\":1,\"control\":\"segment_arousal_delta\",\"segment\":3,\"arousal_delta\":0.35,\"reason\":\"plan wants a chorus lift but realized energy is flat\"}"
then add other CONTROL_JSON strings for tempo_bpm_set, mode_set, or add_instrument when needed."""


def load_few_shot_text() -> str:
    path = Path(__file__).with_name("fewshot_examples.json")
    if not path.exists():
        return FEW_SHOT_FALLBACK
    try:
        payload = json.loads(path.read_text())
    except json.JSONDecodeError:
        return FEW_SHOT_FALLBACK

    examples = payload.get("examples", [])
    if not examples:
        return FEW_SHOT_FALLBACK

    lines = [
        f"Few-shot style ({payload.get('status', 'draft')}): concise per-axis verdicts and CONTROL_JSON fixes.",
    ]
    for idx, example in enumerate(examples[:2], start=1):
        critique_obj = example["good_critique"]
        compact = {
            "verdicts": {
                key: value.get("verdict")
                for key, value in critique_obj.items()
                if isinstance(value, dict) and "verdict" in value
            },
            "suggested_changes": critique_obj.get("suggested_changes", [])[:2],
            "major_issue": critique_obj.get("major_issue", False),
        }
        critique = json.dumps(compact, separators=(",", ":"))
        lines.append(
            f"Example {idx} {example['mismatch_type']}: GOOD CRITIQUE JSON: {critique}"
        )
    return "\n\n".join(lines)


FEW_SHOT = load_few_shot_text()


def build_judge_prompt(objective: dict[str, Any], a1_text: str, a2: MusicDescription | None) -> str:
    raw_plan = objective["plan"]
    plan = {
        "title": raw_plan.get("title", ""),
        "mode": raw_plan.get("mode", ""),
        "tempo_min": raw_plan.get("tempo_min"),
        "tempo_max": raw_plan.get("tempo_max"),
        "arc": raw_plan.get("arc", []),
        "segment_labels": raw_plan.get("segment_labels", []),
        "instrumentation_hints": raw_plan.get("instrumentation_hints", []),
        "lyrics_active": bool(raw_plan.get("lyrics")),
    }
    a2_text = a2.text if a2 else "Not available. Judge using Route A1 only."
    route = "A1 + A2" if a2 else "A1 only"
    plan_json = json.dumps(plan, separators=(",", ":"))
    return f"""{FEW_SHOT}

Now review this candidate. Route: {route}.

PLAN JSON: {plan_json}

A1: {a1_text}

A2: {a2_text}

Respond ONLY in compact JSON. Keep reasons <=12 words and suggested_changes <=2:
{{"mood_base_match":{{"verdict":"match|partial|mismatch","reason":"..."}},"arc_match":{{"verdict":"match|partial|mismatch","reason":"..."}},"instrumentation_fit":{{"verdict":"match|partial|mismatch","reason":"..."}},"out_of_place":{{"verdict":"none|minor_issue|major_issue","reason":"..."}},"suggested_changes":["..."],"major_issue":false}}

Every actionable suggested_changes item MUST start with CONTROL_JSON: plus one compact JSON object.
Allowed controls: segment_arousal_delta(segment 1-3, arousal_delta -0.5..0.5), segment_arousal_set(segment 1-3, arousal -1..1), mode_set, tempo_bpm_set, add_instrument(brass|distorted guitar|synth|piano|strings|bass|drums|acoustic).

Do not output an objective score."""


def judge_fit(
    objective: dict[str, Any],
    endpoint: str = DEFAULT_ENDPOINT,
    model: str = DEFAULT_DIRECTOR_MODEL,
    music_description: MusicDescription | None = None,
    max_tokens: int = 300,
) -> SubjectiveReview:
    a1_text = objective_features_to_text(objective)
    prompt = build_judge_prompt(objective, a1_text, music_description)
    client = OpenAI(base_url=endpoint, api_key="EMPTY")
    start = time.time()
    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
        temperature=0,
        max_tokens=max_tokens,
    )
    elapsed = time.time() - start
    raw = response.choices[0].message.content or ""
    judge = extract_json(raw)
    return SubjectiveReview(
        route="A1+A2" if music_description else "A1-only",
        objective_feature_text=a1_text,
        musicqa_description=music_description,
        judge=judge,
        raw_judge_text=raw,
        elapsed_sec=round(elapsed, 3),
    )


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run advisory subjective review.")
    parser.add_argument("--objective-json", type=Path, required=True)
    parser.add_argument("--endpoint", default=DEFAULT_ENDPOINT)
    parser.add_argument("--director-model", default=DEFAULT_DIRECTOR_MODEL)
    parser.add_argument("--max-tokens", type=int, default=300)
    parser.add_argument("--summary-json", type=Path)
    parser.add_argument("--use-musicqa", action="store_true")
    parser.add_argument("--audio", type=Path)
    parser.add_argument("--musicqa-model-dir", default=DEFAULT_MUSICQA_MODEL_DIR)
    parser.add_argument("--musicqa-gpu")
    parser.add_argument("--musicqa-description-json", type=Path)
    parser.add_argument("--write-musicqa-description-json", type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    objective = load_json(args.objective_json)
    music_description = None
    if args.use_musicqa:
        if args.musicqa_description_json:
            music_description = load_music_description(args.musicqa_description_json)
        else:
            if args.audio is None:
                raise ValueError("--audio is required when --use-musicqa without --musicqa-description-json")
            music_description = describe_audio_with_qwen2_audio(
                audio_path=args.audio,
                model_dir=args.musicqa_model_dir,
                musicqa_gpu=args.musicqa_gpu,
            )
            if args.write_musicqa_description_json:
                write_json(args.write_musicqa_description_json, asdict(music_description))

    review = judge_fit(
        objective=objective,
        endpoint=args.endpoint,
        model=args.director_model,
        music_description=music_description,
        max_tokens=args.max_tokens,
    )
    payload = asdict(review)
    print(json.dumps(payload, indent=2))
    if args.summary_json:
        write_json(args.summary_json, payload)


if __name__ == "__main__":
    main()
