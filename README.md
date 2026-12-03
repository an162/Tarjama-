# Tarjama — Human-in-the-Loop Arabic Machine Translation

A translation environment for **English → Arabic** and **French → Arabic** that keeps getting better
from human feedback. Translators compare outputs from several models, correct them, and an
**agentic pipeline** validates each correction, filters duplicates, stores it, and automatically
prepares the next **QLoRA fine-tuning** round.

**🤗 Fine-tuned model:** [lia39nf/tarjama-nllb-3.3b-lora](https://huggingface.co/lia39nf/tarjama-nllb-3.3b-lora)

## Results

Nine multilingual models were benchmarked on a held-out set of **7,000 parallel pairs**. The best
candidates were then fine-tuned with QLoRA on the project's multi-domain corpus.

| Model | BLEU | METEOR | TER ↓ | chrF++ | COMET |
|---|---:|---:|---:|---:|---:|
| NLLB-200 3.3B, before fine-tuning | 21.24 | 41.45 | 69.01 | 48.58 | 80.29 |
| **NLLB-200 3.3B, fine-tuned** | **48.81** | **73.24** | **30.52** | **76.57** | — |
| NLLB-200 1.3B, fine-tuned | 30.27 | 59.49 | 48.98 | 66.89 | **91.66** |
| Helsinki opus-mt (no fine-tuning) | 40.22 | 67.10 | 42.98 | — | — |

Fine-tuning **more than doubled BLEU** for NLLB-3.3B (21.2 → 48.8) and cut TER from 69.0 to 30.5.
Averages across all translation directions; full tables, figures and discussion are in the
[project report](docs/Translation_Final_Report.pdf).

Other models evaluated: MADLAD-3.3B, Gemma-2-2B, Qwen-3-4B, Qwen2-1.5B, M2M-100, mBART-50, NLLB-600M.

## How the pipeline works

```mermaid
flowchart LR
    T[Translator edits<br/>model outputs] --> P[Preprocessor]
    P --> V[Validator]
    V -->|accepted| D[Deduplicator]
    V -->|rejected| X[(Rejected,<br/>with reason)]
    D -->|new| E[Executor]
    D -->|duplicate| X
    E --> M[(master.jsonl)]
    M --> MO[Monitor]
    MO -->|10k corrections<br/>or 7 days| FT[QLoRA fine-tuning<br/>NLLB]
    MO -->|last 50 corrections| FS[Few-shot prompt]
```

Six agents, coordinated by an **Orchestrator** ([`agentic/orchestrator.py`](agentic/orchestrator.py)):

| Agent | What it does |
|---|---|
| **Preprocessor** | Normalizes Arabic (removes diacritics and tatweel, unifies letter variants such as ى/ئ → ي) and Latin text, detects the language, cleans whitespace and punctuation. |
| **Validator** | Scores each human correction: **chrF (40%)** against model outputs, **length ratio (10%)** and an **LLM judge (50%)** (Qwen2.5-0.5B-Instruct) for meaning and quality. Rejects edits that merely copy a model output, checks that meaning is preserved, and requires near-copies to be judged better than the models. Accepts at a confidence of 0.70 or more, with the reason for every decision. |
| **Deduplicator** | Embeds every sentence with a multilingual MiniLM model and checks a **FAISS** index (cosine similarity ≥ 0.85), so the training data doesn't fill up with repeats. |
| **Executor** | Appends accepted corrections to `master.jsonl` (format in [`examples/`](examples/sample_corrections.jsonl)). |
| **Monitor** | Triggers a fine-tuning cycle after **10,000 corrections or 7 days**, exports the dataset, archives the data and resets the FAISS memory. Between cycles it builds **few-shot prompts** from the latest 50 corrections. |
| **Orchestrator** | Runs batches of corrections through all of the above and returns a decision and reason for each. |

## Fine-tuning

[`agentic/finetuning_models.py`](agentic/finetuning_models.py) contains the fine-tuning runs for
**NLLB-200 3.3B**, **NLLB-200 1.3B** and **Helsinki opus-mt-en-ar**, using Hugging Face
Transformers and PEFT.

NLLB-3.3B default configuration: LoRA **r = 32, α = 64**, dropout 0.05, on the attention (q, k, v, o) and
feed-forward (wi, wo) projections; learning rate 3e-4, effective batch size 32 (4 × 8 gradient
accumulation), 3 epochs. The adapter weights are on Hugging Face:
[lia39nf/tarjama-nllb-3.3b-lora](https://huggingface.co/lia39nf/tarjama-nllb-3.3b-lora)
(usage example on the model page); the configuration is also in [`adapters/nllb-3.3b-lora/`](adapters/nllb-3.3b-lora/).

## Web interface

[`frontend/`](frontend/) is the translator workbench (React, TypeScript, Tailwind, shadcn/ui):
document upload, side-by-side comparison of three model outputs, RTL Arabic editing, batch
submission to the pipeline, translation-memory search and export. It runs in mock mode by default:

```bash
cd frontend && npm install && npm run dev
```

## Repository layout

```
agentic/      6-agent HITL pipeline and fine-tuning code
backend/      Flask API entry point and configuration
frontend/     translator workbench (React)
adapters/     LoRA adapter configuration for fine-tuned NLLB-3.3B
notebooks/    evaluation, fine-tuning and model-download notebooks
examples/     sample correction records
docs/         project report
```

**Note:** `backend/app.py` registers route and storage modules (`routes/`, `services/`) that are
not included in this repository, so the API does not run as-is. The pipeline in `agentic/` can be
used directly from Python:

```python
from agentic.orchestrator import OrchestratorAgent

orchestrator = OrchestratorAgent(path_file_jsonl="master.jsonl")
results = orchestrator.process_batch([
    {"source": "The meeting is postponed.",
     "llm_outputs": {"model1": "...", "model2": "...", "model3": "..."},
     "human_edit": "تم تأجيل الاجتماع."},
])
```

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

The models (NLLB, Qwen2.5-0.5B-Instruct, paraphrase-multilingual-MiniLM-L12-v2) download
automatically from Hugging Face on first use. A GPU is recommended for the judge and for fine-tuning.

Built as an NLP course project at ENSIA (National Higher School of Artificial Intelligence), Fall 2025.
