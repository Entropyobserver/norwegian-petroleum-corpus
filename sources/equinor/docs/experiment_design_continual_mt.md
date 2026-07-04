# Continual Domain Adaptation Experiment Design

## Working Title

Continual Domain Adaptation for English-to-Norwegian Bokmal Petroleum Machine Translation

## Core Idea

This project studies whether a machine translation model adapted to one petroleum subdomain can be continually adapted to another petroleum subdomain without losing its previous domain ability.

The current two-domain setup is:

- **NPD Bokmal**: small, official/regulatory petroleum corpus, mostly 2017, around 10k sentence pairs after Bokmal filtering.
- **Equinor Bokmal**: larger company/news-corporate petroleum corpus, around 52k sentence pairs after LaBSE alignment and SLIDE Bokmal filtering.

This is not just "more data". The two corpora differ in source, time period, genre, institution, style, and terminology distribution.

## Research Questions

**RQ1. New-domain adaptation**

Does training on the newly constructed Equinor corpus improve English-to-Bokmal petroleum MT on Equinor-style company/news text?

**RQ2. Continual transfer**

Does starting from an NPD-adapted LoRA model help Equinor adaptation compared with training on Equinor from the base model?

**RQ3. Forgetting**

Does continual training on Equinor reduce translation quality on the earlier NPD regulatory domain?

**RQ4. Data-size effect**

Are gains from Equinor caused by the Equinor subdomain itself, or simply by having more training data?

## Data Conditions

### D1: NPD Bokmal

Existing cleaned NPD Bokmal split:

```text
data/final_splits_npd_bokmal/train.jsonl
data/final_splits_npd_bokmal/val.jsonl
data/final_splits_npd_bokmal/test.jsonl
```

Role:

- Old domain
- Regulatory/official petroleum text
- Smaller and temporally narrower

### D2: Equinor Bokmal

Current Equinor split:

```text
sources/equinor/data/derived/mt/train.jsonl
sources/equinor/data/derived/mt/val.jsonl
sources/equinor/data/derived/mt/test.jsonl
```

Current version:

```text
v0.3_equinor_docratio_split
train: 42005 sentence pairs from 4152 document pairs
val:    5502 sentence pairs from  519 document pairs
test:   5358 sentence pairs from  519 document pairs
document-pair leakage: 0
```

Role:

- New domain
- Company/news-corporate petroleum text
- Larger and more recent

### D3: Equinor-10k Control

Create a document-level subsample of Equinor train with approximately the same number of sentence pairs as NPD.

Purpose:

- Controls for data size
- Allows comparison between NPD-10k and Equinor-10k

Important:

- Subsample by document pair, not by sentence.
- Keep the same Equinor val/test as the full Equinor condition.

## Model Conditions

### M0: Base

```text
facebook/nllb-200-distilled-600M
```

No fine-tuning.

Purpose:

- General baseline
- Shows how much domain adaptation helps

### M1: NPD-LoRA

```text
Base NLLB -> NPD Bokmal train
```

Purpose:

- Old-domain adapted model
- Baseline for forgetting analysis

### M2: Equinor-10k-LoRA

```text
Base NLLB -> Equinor-10k train
```

Purpose:

- Same-size comparison against NPD
- Tests subdomain effect under similar data size

### M3: Equinor-full-LoRA

```text
Base NLLB -> Equinor-full train
```

Purpose:

- New-domain upper baseline
- Tests benefit of the full Equinor corpus

### M4: NPD -> Equinor-10k Continual LoRA

```text
Base NLLB -> NPD Bokmal -> Equinor-10k
```

Purpose:

- Tests whether NPD pre-adaptation helps same-size Equinor adaptation
- Allows controlled forgetting measurement

### M5: NPD -> Equinor-full Continual LoRA

```text
Base NLLB -> NPD Bokmal -> Equinor-full
```

Purpose:

- Main continual adaptation model
- Tests realistic old-small-domain to new-large-domain adaptation

### Optional M6: Mixed Training

```text
Base NLLB -> NPD Bokmal + Equinor-full mixed
```

Purpose:

- Strong non-continual multi-domain baseline
- Answers whether sequential training is better or worse than simply mixing all available data

### Optional M7: Replay Continual Training

```text
Base NLLB -> NPD Bokmal -> Equinor-full + small NPD replay
```

Replay sizes:

```text
5% NPD replay
10% NPD replay
```

Purpose:

- Tests whether a small amount of old-domain data reduces forgetting

## Evaluation Matrix

Every trained model should be evaluated on both test sets:

| Model | NPD Test | Equinor Test |
|---|---:|---:|
| M0 Base | yes | yes |
| M1 NPD-LoRA | yes | yes |
| M2 Equinor-10k-LoRA | yes | yes |
| M3 Equinor-full-LoRA | yes | yes |
| M4 NPD -> Equinor-10k | yes | yes |
| M5 NPD -> Equinor-full | yes | yes |
| M6 Mixed | yes | yes |
| M7 Replay | yes | yes |

This matrix is the center of the paper.

## Metrics

### General MT Metrics

- BLEU
- chrF

### Domain/Terminology Metrics

- FTA using the petroleum glossary
- Term coverage
- Term accuracy by domain if possible

### Bokmal Consistency

Run SLIDE on model outputs:

```text
generated Norwegian -> SLIDE -> Bokmal / Nynorsk / uncertain
```

Report:

- Percentage confident Bokmal
- Percentage uncertain
- Percentage likely Nynorsk

This is especially important because the target language is not just "Norwegian", but specifically Bokmal.

### Continual Learning Metrics

Forgetting on NPD:

```text
Forget_NPD = Score(M1, T_NPD) - Score(M5, T_NPD)
```

New-domain adaptation gain:

```text
Gain_Equinor = Score(M5, T_Equinor) - Score(M1, T_Equinor)
```

Equinor-only comparison:

```text
Continual_Benefit = Score(M5, T_Equinor) - Score(M3, T_Equinor)
```

Data-size effect:

```text
Size_Effect = Score(M3, T_Equinor) - Score(M2, T_Equinor)
```

Same-size subdomain effect:

```text
Subdomain_Effect = Score(M2, T_Equinor) - Score(M1, T_Equinor)
```

## Expected Result Patterns

### Pattern A: Continual Training Helps Without Much Forgetting

```text
M5 improves Equinor test
M5 keeps NPD test close to M1
```

Interpretation:

Sequential LoRA adaptation transfers useful petroleum-domain knowledge from NPD to Equinor while preserving most old-domain ability.

### Pattern B: Continual Training Helps but Forgets

```text
M5 improves Equinor test
M5 drops clearly on NPD test
```

Interpretation:

Continual adaptation improves the new company domain but causes measurable forgetting of the older regulatory domain.

### Pattern C: Equinor-Only Beats Continual

```text
M3 > M5 on Equinor test
```

Interpretation:

NPD pre-adaptation does not help Equinor adaptation; petroleum subdomains differ enough that sequential initialization may be suboptimal.

### Pattern D: Mixed/Replay Is Best

```text
M6 or M7 gives high Equinor score and lower NPD forgetting
```

Interpretation:

Replay or mixed-domain training is a better strategy for stable multi-domain petroleum MT than naive sequential adaptation.

## Required Implementation Work

### 1. Convert Equinor MT Files to Training Format

Current Equinor files use:

```json
{"en": "...", "no": "..."}
```

The existing training loader expects:

```json
{"source": "...", "target": "...", "metadata": {...}}
```

Create derived files:

```text
sources/equinor/data/derived/mt_train_ready/train.jsonl
sources/equinor/data/derived/mt_train_ready/val.jsonl
sources/equinor/data/derived/mt_train_ready/test.jsonl
```

Each row should keep metadata:

```json
{
  "source": "English sentence",
  "target": "Norwegian Bokmal sentence",
  "metadata": {
    "corpus": "equinor",
    "en_doc_id": "...",
    "no_doc_id": "...",
    "labse_score": 0.84,
    "bokmal_score": 0.99,
    "nynorsk_score": 0.01
  }
}
```

### 2. Create Equinor-10k Train

Create a document-level subsample from Equinor train:

```text
sources/equinor/data/derived/mt_train_ready_10k/train.jsonl
```

Keep:

```text
val = full Equinor val
test = full Equinor test
```

### 3. Add Configs

Add configs for:

```text
experiments/en_no_bokmal/config_equinor_10k.yaml
experiments/en_no_bokmal/config_equinor_full.yaml
experiments/en_no_bokmal/config_mixed.yaml
```

### 4. Add Continual LoRA Loading

Current trainer creates a fresh LoRA adapter every time.

Needed behavior:

```text
load base NLLB
load existing NPD LoRA adapter
continue training adapter on Equinor data
```

Likely implementation:

```python
from peft import PeftModel

base_model = AutoModelForSeq2SeqLM.from_pretrained(...)
model = PeftModel.from_pretrained(base_model, npd_lora_path, is_trainable=True)
```

### 5. Add Cross-Domain Evaluation

Current training evaluates mostly on the config test set.

Need a script that evaluates any final model on:

```text
NPD test
Equinor test
```

Output one CSV:

```text
outputs/continual/evaluation_matrix.csv
```

Suggested columns:

```text
model_id
train_condition
test_domain
bleu
chrf
fta
bokmal_output_percent
seed
model_path
```

## Recommended First Run

Start with one seed only:

```text
seed = 42
```

Run:

```text
M0 Base
M1 NPD-LoRA
M2 Equinor-10k-LoRA
M3 Equinor-full-LoRA
M4 NPD -> Equinor-10k
M5 NPD -> Equinor-full
```

After the pipeline works, repeat with:

```text
seeds = [42, 123, 456]
```

## Paper Positioning

This can be written as a data-and-adaptation paper:

> We construct a Bokmal-filtered Equinor petroleum MT corpus and study sequential LoRA adaptation from a smaller regulatory petroleum corpus to a larger corporate petroleum corpus.

The main contribution is not simply the new corpus or the extra training, but the combination of:

- Bokmal-aware corpus construction
- document-level splitting
- LaBSE sentence alignment
- subdomain-aware petroleum MT evaluation
- continual adaptation and forgetting analysis

## Current Status

Done:

- Equinor crawl
- extraction
- pairing
- sentence units
- LaBSE alignment
- SLIDE Bokmal filtering
- document-level split
- quality-check notebook
- LLM/RAG derived corpora

Still needed:

- training-ready Equinor conversion
- Equinor-10k document-level subset
- configs
- continual LoRA loading
- cross-domain evaluation script
- final experiment runs
