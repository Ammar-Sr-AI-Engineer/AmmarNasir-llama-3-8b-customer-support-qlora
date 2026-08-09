# Llama-3-8B QLoRA Fine-Tuning on Bitext Customer Support

A parameter-efficient fine-tuning (QLoRA) pipeline that adapts **Meta-Llama-3-8B-Instruct** to the **Bitext customer-support LLM chatbot** dataset — a companion project to [`../PEFT`](../PEFT), which fine-tuned the same base model on the general-purpose OpenAssistant-Guanaco dataset instead.

**Trained model (LoRA adapter):** [huggingface.co/AmmarNasir/llama-3-8b-customer-support-qlora](https://huggingface.co/AmmarNasir/llama-3-8b-customer-support-qlora)
**Full results write-up:** [`results.md`](results.md) — method, held-out eval numbers, base-vs-fine-tuned comparisons, and engineering notes.

## What's different from `../PEFT`

- **Dataset**: [`bitext/Bitext-customer-support-llm-chatbot-training-dataset`](https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset) — 26,872 instruction/response pairs across 27 customer-service intents (order cancellation, refunds, account management, payments, shipping, etc.), license CDLA-Sharing-1.0.
- **Dataset shape**: Bitext ships as separate `instruction`/`response` columns (not a pre-flattened `text` field like Guanaco), and only exposes a single `"train"` split. Every training/eval script here adds one mapping step to build a `text` field in the same `"### Human: ... ### Assistant: ..."` shape Guanaco already used, and slices held-out examples directly out of `"train"` — so everything downstream (quantization, LoRA config, evaluation logic) is unchanged.
- **Everything else** (base model, 4-bit NF4 quantization, LoRA config, trainer, evaluation/comparison/serving approach) is identical to `../PEFT`.

## Environment — reuses `../PEFT/venv`

No separate virtual environment is installed for this project. Scripts are run using the existing PEFT project's venv directly:

```bash
wsl /mnt/c/Users/ammar/Downloads/Projects/Finetunings/PEFT/venv/bin/python fine_tune.py
```

(`requirements.txt` is included here for reference/portability in case you ever want to set up an isolated venv instead — see `../PEFT/Guide for venv.md`.)

## What's in this repo

| File | Purpose |
|---|---|
| [`fine_tune.py`](fine_tune.py) | Smoke-test QLoRA training run (1K examples, 100 steps) |
| [`fine_tune_full.py`](fine_tune_full.py) | Full-scale training (full dataset, 90/10 train/val split, early stopping, TensorBoard logging) |
| [`merge_and_save.py`](merge_and_save.py) | Merges the trained LoRA adapter into the base model |
| [`evaluate.py`](evaluate.py) | Held-out perplexity + qualitative generation |
| [`compare_base_vs_finetuned.py`](compare_base_vs_finetuned.py) | Base vs. fine-tuned perplexity/qualitative comparison |
| [`demo_diverse_questions.py`](demo_diverse_questions.py) | Base vs. fine-tuned generations on fresh, hand-written questions across different support intents |
| [`serve.py`](serve.py) | FastAPI server (`/health`, `/generate`) for local inference |

## Usage

```bash
wsl /mnt/c/.../PEFT/venv/bin/python fine_tune.py                     # smoke-test training run
wsl /mnt/c/.../PEFT/venv/bin/python merge_and_save.py                # merge adapter into a standalone model
wsl /mnt/c/.../PEFT/venv/bin/python evaluate.py                      # held-out perplexity + qualitative check
wsl /mnt/c/.../PEFT/venv/bin/python compare_base_vs_finetuned.py     # base vs. fine-tuned comparison
wsl /mnt/c/.../PEFT/venv/bin/python serve.py                         # local inference API on :8000
```

## Method

- **Base model**: `meta-llama/Meta-Llama-3-8B-Instruct`, 4-bit NF4 quantized (`bitsandbytes`).
- **Adapter**: LoRA (`r=16`, `alpha=32`, dropout `0.05`) on `q_proj`/`k_proj`/`v_proj`/`o_proj`.
- **Dataset**: [`bitext/Bitext-customer-support-llm-chatbot-training-dataset`](https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset) (~26.9K examples, single `train` split).
- **Trainer**: TRL's `SFTTrainer`, `paged_adamw_8bit` optimizer, bf16 compute.

## Author

**Ammar Nasir** - AI Engineer

## License

MIT — same terms as [`../PEFT`](../PEFT).
