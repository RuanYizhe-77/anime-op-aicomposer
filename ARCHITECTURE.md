# Architecture

AI Composer turns a fictional anime story brief into a sung Japanese opening theme through a fixed six-stage pipeline wrapped in an iterate-until-it-passes loop. The pipeline shape is invariant; what changes per run is the story-specific content the language model produces and the candidates the loop selects.

```
⓪ read brief → ① plan → ② plan→conditions → ③ generate (best-of-N + mutation)
                                                   ↓
                              ⑥ revise & repeat ← ⑤ review ← ④ render (no-op)
                                       ↓ (threshold met)
                                   finalize + name
```

---

## Two models, two jobs

- **A language model (Qwen2.5-32B-Instruct)** is the *director*: it reads the brief, writes the plan as natural-language stage directions, writes the Japanese lyrics and the audio-generation caption, offers subjective critique, proposes the per-round "inspiration mutation," and turns reviewer feedback into concrete revisions.
- **An audio model (ACE-Step 1.5)** is the *instrument*: given a caption, structured lyrics, and basic controls, it sings the theme directly as audio. There is no symbolic-MIDI stage and no separate vocal synthesizer.

The split matters: the language model does the open-ended, story-dependent creative work; the audio model produces real, pleasant Japanese singing. Neither is asked to do the other's job.

---

## Stage by stage

**⓪ Read the brief.** The input is a short fictional anime brief in Japanese (logline, world, synopsis, genre). No emotion/arc/tempo/key answer is given — the system must infer all of it.

**① Plan (language → targets).** The language model writes the OP as 2–5 natural-language *stage directions* — what each section should feel like, its instrumentation, density, and whether it is the climax. **It is explicitly forbidden from inventing numbers** (valence, BPM, key); a validator rejects any plan that supplies them.

Deterministic code then derives the machine-readable targets from that language — a small, purpose-built **translator** (keyword matching + priority rules). For example: words like *quiet / sparse / 静か / 海辺* → low energy; *explosive / climax / 爆 / 戦 / サビ* → peak energy; *battle / 闇 / 霧* → minor mode; *healing / 陽 / 猫* → major. Energy maps to an ordinal proxy (low ≈ 0.20, mid ≈ 0.50, peak ≈ 0.80); tempo maps to a coarse bucket (slow 70–90, mid 100–130, fast 145–170 BPM).

This is a deliberate design choice. The translator is intentionally simple — it could be made far more sophisticated (synonym expansion, context awareness, learned classifiers) — but the targets are kept at a **coarse granularity** (class + bucket + ordinal) rather than faking precision the model can't reliably provide. The story-dependence lives in the model's words; the code only standardizes them. Because the input varies per story, the output varies per story — this is not a fixed template.

**② Plan → conditions.** The derived plan becomes ACE-Step conditions: an English caption, structure-tagged Japanese lyrics (`[Intro] [Verse] [Chorus] …`), and BPM / key / seed.

**③ Generate (evolutionary sampling).** Each round generates **N base candidates plus one "inspiration mutation"** — a bolder re-interpretation rather than a small tweak.

**④ Render.** A no-op for this backbone: ACE-Step emits audio directly, so there is nothing to render from symbols.

**⑤ Review (two layers).** Detailed below.

**⑥ Iterate or finalize.** If the round's best candidate misses the threshold, the system revises **only the inputs** (caption / lyrics / structure tags / BPM / key / seed) based on the advisory feedback and regenerates. Model weights are never touched. The running best (the *elite*) is always retained. After a bounded number of rounds, or once the threshold is met, the loop finalizes the elite and the language model names the track.

---

## The reviewer

### Objective layer — the hard gate (pure code, reproducible)

The pass/fail decision is made entirely by deterministic code. With vocals present, the score is a weighted sum:

| Axis | Weight | What it measures |
|---|---|---|
| **Arc** | 0.252 | Does the energy envelope follow the planned shape, and does the chorus land as the energy peak? |
| **Hook** | 0.210 | Is there a clear, repeated, memorable section? |
| **Soundness** | 0.210 | Tempo stability, key/tonal clarity, absence of artifacts. |
| **Congruence** | 0.168 | Do realized mode/tempo/energy match the planned emotional targets? |
| **Vocal** | 0.160 | Vocal delivery: rhyme (0.30) + prosody (0.30) + **lyric adherence** (0.40). |

Arc and Hook are the most reliable axes; Congruence and Soundness are coarser. The same audio always yields the same score.

**Lyric-adherence chain.** Checking "did it actually sing the intended lyrics?" is its own pipeline, because the full mix confuses ASR: **Demucs** isolates the vocal → voice-activity detection slices sung segments → **faster-whisper** (Japanese) transcribes → an order-aware character/mora alignment compares against the intended lyrics, with a **soft, coverage-first threshold** (high overlap → full credit; partial → linear; very low → penalized). The softness is deliberate — ASR itself is noisy, so the metric rewards approximate coverage rather than demanding an exact match.

### Subjective layer — advisory only

The language and audio models also weigh in, but **never on the gate**:

- **A1** — features are described in text and the language model judges them, returning parameterized suggestions.
- **A2** — an audio-understanding model listens to the clip directly.
- **A3** — the language model checks semantic fit between the brief and the generated lyrics (so a "healing" brief doesn't get sung with battle lyrics).

These produce hints that shape the next round's revisions; they do not decide pass/fail.

---

## The loop as evolutionary search

The iterate step is a small evolutionary algorithm: the **population** is the round's candidates, **variation** comes from feedback-driven revision plus the inspiration mutation, **selection** is the pure-code objective reviewer, and **elitism** keeps the running best. Because of elitism, the mutation is pure upside — a better mutation becomes the new elite; a worse one is simply discarded. In practice, the mutation candidate sometimes overturns the incumbent and becomes the new best, which is the clearest sign the evolutionary step adds value.

---

## Dataset

The input set is a collection of **original fictional Japanese anime briefs** spanning multiple genres (battle/SF, mystery, healing/slice-of-life, sports, and more), several per genre. Crucially, **no brief is annotated with its emotion, arc, tempo, or key** — the planner must infer everything from the story. The set is split into development and held-out subsets, with every genre represented in both, so the system is exercised on contrasting tones rather than tuned to a single one.

---

## Evidence chain

Every run is fully traceable. The run folder records each stage as a named artifact — the brief, the plan (language directions *and* code-derived targets), the generation conditions, then per round the objective scores, a score radar, the selected candidate, and the lyric-alignment result — ending in the final selection, the loop curve, and a human-readable `CHAIN.md` that walks the whole decision path. Anyone can re-derive how a given OP was chosen.

---

## Honest limitations

- **Metadata control is coarse.** The audio backbone does not strictly obey requested BPM/key, so Congruence is the weaker axis.
- **No claim of objective "good music."** The goal is a system that runs end-to-end, measurably improves emotional/structural fit across rounds, and selects an OP that clears the bar within sampling — not a proof that the output is objectively good. Musical quality is ultimately subjective, so the objective reviewer is a *reference standard*, not an absolute verdict.
- **ASR is noisy**, so lyric adherence is intentionally lenient.
- **Some metrics retain false positives** — the code measures the *shape* of a signal, not its *meaning*, so two different intents that share surface features (e.g. both want rising tension in a minor key) can score similarly. The advisory semantic check (A3) exists partly to offset this.
