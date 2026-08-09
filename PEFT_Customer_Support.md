# PEFT-CustomerSupport — Setup & Usage Guide

This project fine-tunes **Meta-Llama-3-8B-Instruct** on the **Bitext customer-support chatbot dataset**, reusing the QLoRA pipeline originally built in the sibling `../PEFT` project (Llama-3-8B + OpenAssistant-Guanaco).

---

## 1. Project structure

```
PEFT-CustomerSupport/
├── fine_tune.py                    # smoke test (train[:1000], 100 steps)
├── fine_tune_full.py               # full run, 90/10 split, 3 epochs (not yet executed)
├── merge_and_save.py               # merges adapter → merged_customer_support_model/
├── evaluate.py                     # held-out perplexity + qualitative samples
├── compare_base_vs_finetuned.py    # base vs. fine-tuned perplexity comparison
├── serve.py                        # FastAPI server on :8000
├── requirements.txt                # reference copy (venv is reused, not reinstalled)
├── .gitignore
└── README.md
```

---

## 2. Environment — reuses `../PEFT/venv`

No separate virtual environment is installed for this project. Every script runs using the existing `PEFT` project's venv Python interpreter directly:

```bash
wsl /mnt/c/Users/ammar/Downloads/Projects/Finetunings/PEFT/venv/bin/python <script.py>
```

Run this from inside `PEFT-CustomerSupport/` (the script uses relative paths like `./results`, `./merged_customer_support_model`, so your current working directory should be this project folder even though the interpreter lives elsewhere).

If you ever want a fully isolated environment instead, `requirements.txt` in this folder is a ready-to-use copy — see `../PEFT/Guide for venv.md` for the two reuse-vs-isolate options.

---

## 3. What's different from `../PEFT`

- **Dataset**: [`bitext/Bitext-customer-support-llm-chatbot-training-dataset`](https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset) — 26,872 instruction/response pairs across 27 customer-service intents (order cancellation, refunds, account management, payments, shipping, etc.). License: CDLA-Sharing-1.0.
- **Dataset shape**: Bitext ships as separate `instruction`/`response` columns and only exposes a single `"train"` split (no `"test"` split). Every training/eval script adds one mapping step right after `load_dataset(...)`:
  ```python
  def to_guanaco_format(example):
      return {"text": f"### Human: {example['instruction']}### Assistant: {example['response']}"}

  dataset = dataset.map(to_guanaco_format)
  ```
  This builds a `text` field in the same `### Human: ... ### Assistant: ...` shape Guanaco already used, so everything downstream — quantization config, `LoraConfig`, `SFTConfig`, and the `### Assistant:` prompt-splitting logic in `evaluate.py`/`compare_base_vs_finetuned.py` — is unchanged from the original project.
- **Held-out eval, without a real test split**: since Bitext has no separate `"test"` split, held-out examples are sliced directly out of `"train"` — `train[1000:1200]` for eval, disjoint from the `train[:1000]` slice used in the smoke test. This mirrors how `../PEFT/evaluate.py` already worked (it also sliced Guanaco's `"train"` split rather than using a `"test"` split).
- **Everything else** (base model, 4-bit NF4 quantization, LoRA `r=16/alpha=32` on `q/k/v/o_proj`, `SFTTrainer`, `paged_adamw_8bit`, bf16) is identical to `../PEFT`.

---

## 4. Usage — run in this order

```bash
# 1. Smoke test — verifies the pipeline end-to-end on a small slice
wsl /mnt/c/Users/ammar/Downloads/Projects/Finetunings/PEFT/venv/bin/python fine_tune.py

# 2. Merge the trained LoRA adapter into a standalone model
wsl /mnt/c/Users/ammar/Downloads/Projects/Finetunings/PEFT/venv/bin/python merge_and_save.py

# 3. Held-out perplexity + qualitative check
wsl /mnt/c/Users/ammar/Downloads/Projects/Finetunings/PEFT/venv/bin/python evaluate.py

# 4. Base vs. fine-tuned comparison (does the adapter actually help?)
wsl /mnt/c/Users/ammar/Downloads/Projects/Finetunings/PEFT/venv/bin/python compare_base_vs_finetuned.py

# 5. Local inference API
wsl /mnt/c/Users/ammar/Downloads/Projects/Finetunings/PEFT/venv/bin/python serve.py
```

Once `serve.py` is running (`Uvicorn running on http://0.0.0.0:8000`), test it with:
```bash
curl -X POST http://127.0.0.1:8000/generate \
  -H "Content-Type: application/json" \
  -d '{"prompt": "### Human: I want to cancel my order### Assistant:", "max_new_tokens": 128}'
```
Or open `http://127.0.0.1:8000/docs` for the interactive Swagger UI.

**Full-scale training** (`fine_tune_full.py`) is written and ready but deliberately not run yet — it's a multi-hour run over the full ~26.9K-example dataset with a 90/10 train/val split. Launch it manually when ready:
```bash
wsl /mnt/c/Users/ammar/Downloads/Projects/Finetunings/PEFT/venv/bin/python fine_tune_full.py
wsl /mnt/c/Users/ammar/Downloads/Projects/Finetunings/PEFT/venv/bin/python -m tensorboard.main --logdir ./results_full
```

---

## 5. Verification checklist

- [ ] `fine_tune.py` — loss trends down over ~100 steps; `results/checkpoint-100/` produced
- [ ] `merge_and_save.py` — `merged_customer_support_model/` produced
- [ ] `evaluate.py` — held-out eval_loss/perplexity printed; qualitative generations are on-topic customer-support responses
- [ ] `compare_base_vs_finetuned.py` — fine-tuned adapter shows lower perplexity than the base model (same kind of improvement as the ~40% seen in `../PEFT`)
- [ ] `serve.py` — `/health` and `/generate` respond correctly to a sample customer-support prompt
- [ ] `fine_tune_full.py` — run later, once the smoke test above looks good

---

## 6. Method reference

| Setting | Value |
|---|---|
| Base model | `meta-llama/Meta-Llama-3-8B-Instruct` |
| Quantization | 4-bit NF4 (`bitsandbytes`), double quant, bf16 compute |
| LoRA | `r=16`, `alpha=32`, dropout `0.05`, targets `q_proj`/`k_proj`/`v_proj`/`o_proj` |
| Dataset | `bitext/Bitext-customer-support-llm-chatbot-training-dataset` (~26.9K rows, single `train` split) |
| Trainer | TRL `SFTTrainer`, `paged_adamw_8bit`, bf16 |
