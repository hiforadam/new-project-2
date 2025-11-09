# Pattern Trigger AI
**A meaning-guided, pattern-based reasoning framework** that learns *how to use patterns* — not just to detect them.  
This project combines three core ideas:
- **Meaning‑Space Guided Learning (train-time):** learns the semantic “meaning space” per pattern/sensor and reweights token/transition statistics before persisting.
- **Pattern Utilization Layer (PUL):** gates and blends patterns by structural/similarity signals, dynamically influenced by an inter‑pattern graph.
- **Pattern Semantic Realigner (PSR):** adaptively realigns low‑confidence tokens during inference using a probability/similarity mix — no hardcoded lexicons.

> No hardcoded word lists. All decisions come from data statistics, structure, and learned pattern relations.

---

## Table of Contents
- [Features](#features)
- [Quickstart](#quickstart)
- [Data Format](#data-format)
- [Training](#training)
- [Inference](#inference)
- [Artifacts](#artifacts)
- [Terminal Test Recipes](#terminal-test-recipes)
- [Key Flags](#key-flags)
- [Architecture](#architecture)
- [Troubleshooting](#troubleshooting)
- [License](#license)

---

## Features
- **Meaning‑Space (train)**: builds semantic centroids per sensor; computes token weights by tf × idf_across_sensors × specificity; reweights uni/bi models accordingly.
- **PUL (infer)**: structure/similarity‑aware gating of patterns (sensors) with influence graph & delta similarities.
- **PSR (infer)**: adaptive threshold + candidate adoption tuned by certainty (concentration & entropy) and target‑length progress.
- **Style profiles, repetition control, dynamic sectioning** and light post‑processing for readable outputs.
- **Zero lexical hardcoding**: everything is statistical and data‑driven.

---

## Quickstart
```bash
# 1) (Optional) Create and activate a venv
python3 -m venv .venv && source .venv/bin/activate

# 2) Install dependencies (adjust if needed)
pip install -r requirements.txt  # or: pip install regex numpy pillow

# 3) Project layout (suggested)
mkdir -p data artifacts outputs logs
# Put your corpus at: data/corpus.jsonl

# 4) Train
python3 main.py train --data data/corpus.jsonl --out artifacts --meaning-alpha 0.6

# 5) Infer (markdown output)
python3 main.py infer \
  --prompt "explain how ai works" \
  --artifacts artifacts \
  --len 160 --rep-penalty 0.82 --temp 0.95 \
  --influence 0.6 --delta 0.45 --diversity 0.35 \
  --pul-alpha 0.6 \
  --realign-strength 0.6 \
  --trace-thought \
  --format markdown | tee outputs/example_explain_ai.md
```

---

## Data Format
Provide a **JSONL** file where each line contains a *minimal, clean* text unit:
```json
{"text": "Artificial intelligence refers to systems that can learn patterns..."}
{"text": "Data quality matters because noise and bias propagate through training..."}
{"text": "Compare supervised and unsupervised learning: objectives, signals, workflows."}
```
The trainer performs light filtering (length, repetition, etc.) before building models and meaning space.

---

## Training
```bash
python3 main.py train --data data/corpus.jsonl --out artifacts --meaning-alpha 0.6
```
**Meaning‑Space** learns per‑sensor token weights and specificity; then **models are reweighted** (uni/bi) before saving — nothing is deleted, only scaled by the learned meaning signals.

Artifacts saved (see [Artifacts](#artifacts)).

---

## Inference
Basic example:
```bash
python3 main.py infer \
  --prompt "how does machine learning differ from ai" \
  --artifacts artifacts \
  --len 180 --rep-penalty 0.82 --temp 0.9 \
  --pul-alpha 0.6 --realign-strength 0.6 \
  --trace-thought --format markdown | tee outputs/diff_ml_ai.md
```

Focus on PSR only:
```bash
python3 main.py infer \
  --prompt "describe pattern reasoning in ai" \
  --artifacts artifacts \
  --pul-alpha 0.0 --realign-strength 0.7 \
  --trace-thought --format markdown | tee outputs/psr_only.md
```

Parameter sweep (example):
```bash
for a in 0.3 0.6 0.9; do
  echo "=== pul-alpha=$a ==="
  python3 main.py infer --prompt "explain deep learning" \
    --artifacts artifacts --pul-alpha $a --realign-strength 0.6 --len 160 \
    --format text | tee -a outputs/sweep_pul_alpha.txt
done

for s in 0.3 0.6 0.9; do
  echo "=== realign-strength=$s ==="
  python3 main.py infer \
    --prompt "what is natural language processing" \
    --artifacts artifacts --pul-alpha 0.6 --realign-strength $s \
    --len 150 --format text | tee -a outputs/sweep_psr_strength.txt
done
```

---

## Artifacts
After training, `artifacts/` contains:
- `stopwords.json`
- `sensor_keywords.json`
- `graph.json` *(inter‑pattern influence graph)*
- `pattern_deltas.json` *(cross‑sensor similarity deltas)*
- `sensor_token_models.json` *(uni/bi models after meaning‑space reweighting)*
- `pause_stats.json`
- `style_profile.json`
- `template_banks.json`
- `weights.json` *(frequency‑based token weights)*
- `pattern_utilization.json` *(PUL profiles: thresholds, structural signatures, context models)*
- `meaning_space.json` *(per‑sensor token weights + specificity + entropy)*

Inspect examples with `jq`:
```bash
# Top tokens that define "insights" in the meaning space
jq '.space.insights.uni | to_entries[:10]' artifacts/meaning_space.json

# PUL similarity thresholds learned for "compare"
jq '.profiles.compare.sim_stats' artifacts/pattern_utilization.json
```

---

## Terminal Test Recipes

**Prepare folders (avoid “no such file or directory”):**
```bash
mkdir -p outputs logs
```

**Log full trace to JSON:**
```bash
python3 main.py infer \
  --prompt "how do neural networks learn" \
  --artifacts artifacts \
  --pul-alpha 0.6 --realign-strength 0.6 \
  --trace-thought --format markdown > logs/infer_trace_$(date +%Y%m%d_%H%M%S).json
```

**Batch prompts:**
```bash
for p in "what is ai" "how does ai learn" "why is ai important"; do
  echo "🧠 $p"
  python3 main.py infer --prompt "$p" \
    --artifacts artifacts --pul-alpha 0.6 --realign-strength 0.6 \
    --len 160 --format markdown > outputs/test_$(echo $p | tr ' ' '_').md
done
```

**Compare outputs across runs (Unix `diff`):**
```bash
diff -u outputs/test_what_is_ai.md outputs/test_how_does_ai_learn.md | less
```

**Gate activity snapshot (requires `jq`):**
```bash
python3 main.py infer \
  --prompt "analyze how ai models improve over time" \
  --artifacts artifacts --trace --format json \
  | jq '.thought[].pul_gate_top' | sort | uniq -c
```

---

## Key Flags
| Flag | Purpose | Notes |
|------|---------|-------|
| `--meaning-alpha` | Train-time strength of meaning‑space reweighting | 0..1 (default 0.6) |
| `--pul-alpha` | Strength of PUL gates at inference | Larger → stronger structural/similarity gating |
| `--realign-strength` | PSR adoption probability | Larger → more aggressive token realignment |
| `--psr-topk` / `--psr-temp` | Candidate set size / temperature in PSR | Fine‑tune per dataset |
| `--len` | Target output length (tokens) | PSR adapts to progress towards target length |
| `--trace` / `--trace-thought` | Debug traces | To inspect sensors/gates/token steps |
| `--rep-penalty` / `--diversity` | Repetition & diversity shaping | Tune for readability |

---

## Architecture
```
              ┌───────────────────────────┐
              │        Training           │
              │  Meaning‑Space Builder    │
Input Corpus ─┤  (per-sensor centroids,   ├─► Reweighted uni/bi models + artifacts
              │   specificity, idf, etc.) │
              └─────────────┬─────────────┘
                            │
                            ▼
                ┌───────────────────────┐
Prompt ───────► │  Pattern Utilization  │  ──► mixed token dist (uni/bi + gates + graph)
                │        Layer (PUL)    │
                └─────────────┬─────────┘
                              │
                              ▼
                 ┌──────────────────────┐
                 │  Pattern Semantic    │  ──► realigned token sequence
                 │     Realigner (PSR)  │
                 └──────────────────────┘
```

---

## Troubleshooting
- **`No such file or directory` (logs/outputs):** create folders first: `mkdir -p logs outputs`.
- **Very terse outputs:** reduce `--pul-alpha` or `--realign-strength`, or keep `--psr-auto` enabled (default) to relax thresholds when certainty is low.
- **Overly technical tone:** set `--style-profile concise` or lower `--realign-strength`.
- **Low diversity:** increase `--diversity` slightly (e.g., `0.4`–`0.5`).

---

## License
MIT (add your name/year).
