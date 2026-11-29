# Leviosa

**An American accent coach that hears what you actually said, not what you meant to say.**

Record a sentence. Leviosa finds every sound you made, compares it with General American, and
tells you which sound to fix first, how to fix it, and what it should sound like. It runs
entirely on your machine.

## Why it's hard

Speech models are trained to understand you, not to judge you. Whisper turns "I sink so" into
"I think so". A standard phoneme recognizer hears a British "car" as `kɑːɹ`, because its
training labels came from the dictionary instead of from listening. Off-the-shelf models hide
exactly the mistakes a learner needs to hear about.

## How it works

```
mic → ffmpeg (16 kHz mono, silence trimmed)
    ├─ wav2vec2 trained on L2-ARCTIC   what accented speakers actually say
    ├─ wav2vec2 trained on espeak      flap T, rolled R, retroflex T
    ├─ Whisper                         which words you meant
    └─ CMUdict + American surface rules (flaps, glottal T, linking)
         → weighted Needleman–Wunsch alignment of both recognizers
         → acoustic checks on force-aligned spans
         → ranked, graded feedback
```

- **Two recognizers, one verdict.** A mistake counts as confirmed when both models hear it, when
  it's a known accent pattern, or when it repeats. Model noise is random; real accent features
  are consistent.
- **Acoustics where the labels lie.** Each check is normalized to the speaker, so it works for
  any voice:
  - R quality: F3 ratio
  - Aspiration of P/T/K: voice onset time
  - Dark L: F2 ratio
  - V/W: log-probability ratio
- **CTC Viterbi forced alignment** places every word, even when sounds were dropped. You can
  replay your own version of any word.
- **American speech isn't penalized.** Flaps, glottal T, weak forms, dropped H and T/D + you →
  ch/j are all accepted.
- **The voice says what the coach teaches.** Kokoro-82M is fed phonemes, not text, built from
  the same pronunciations used for scoring.

## Results

| | Before | After |
|---|---|---|
| Indian-English voices, score (issues found) | 94–99 (2–6) | 77–87 (18–31) |
| American voices, score | 99 | 96 |
| False alarms on normal American speech (268 recordings) | 9–51% | 0–2% |
| Word clips with exactly the right word | 39% | 64% (Whisper's timestamps: 37%) |
| Word clips with bleed from neighboring words | 23% | 3% |

Thresholds are calibrated on CMU ARCTIC, L2-ARCTIC and Svarah (100+ speakers, 19 Indian
languages). The score benchmark uses synthetic voices, so real accents will vary.

## Features

- **Practice:** a random sentence, an American reference voice, then your recording.
- **Lessons:** 22 connected-speech processes ("gonna", linking, the held T). Each phrase accepts
  either the casual or the careful form and tells you which one you used.
- **Open mic:** say anything and every word is checked.
- **Lookup:** IPA, a plain-English respelling (`comfortable` → `KUHM-fur-duh-buhl`) and audio
  for any word or sentence.

## Run it

Requires [uv](https://docs.astral.sh/uv/) and `ffmpeg`.

```bash
uv sync
uv run python -m app      # http://127.0.0.1:8000
uv run pytest
```

The first run downloads about 3.3 GB of models. After that, everything runs offline on CUDA,
Apple MPS or CPU.

| Variable | Purpose |
|---|---|
| `ACCENT_WHISPER_MODEL` | Whisper size (default `small.en`) |
| `ACCENT_PHONEME_MODEL`, `ACCENT_DETAIL_MODEL` | Override the two recognizers |
| `ACCENT_VOICE` | Kokoro voice (default `af_heart`) |
| `ACCENT_PASSWORD` | Require a password on every page and API call |
| `ACCENT_SAVE_DIR` | Where recordings are saved for debugging (`""` turns saving off) |

## Evaluation

```bash
uv run python scripts/eval_corpus.py run && uv run python scripts/eval_corpus.py report
uv run python scripts/eval_l2arctic.py run && uv run python scripts/eval_l2arctic.py report
```

The first script reports flag rates per native language and gender. The second reports catch
and false-alarm rates against expert phone annotations.

## Limitations

- Scoring covers individual sounds only, not intonation, rhythm or word stress.
- TH vs D/T and Indian Z → S can't be detected reliably yet.
- The L2-ARCTIC data is licensed for non-commercial use only.
