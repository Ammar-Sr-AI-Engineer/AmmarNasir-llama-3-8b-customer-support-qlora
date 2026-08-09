# Fine-Tuning Llama-3-8B for Customer Support with QLoRA — Results

## Summary

I fine-tuned **Meta-Llama-3-8B-Instruct** into a customer-support assistant using **QLoRA** (4-bit quantized base model + LoRA adapters) on the [Bitext customer-support dataset](https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset) (~26.9K examples across 27 support intents), trained end-to-end on a single consumer laptop GPU (RTX 4090 Laptop, 16GB VRAM).

**Headline result: held-out perplexity improved 79% over the base model (8.87 → 1.87)**, while training only **0.17% of the model's 8 billion parameters**.

---

## Method

| Component | Detail |
|---|---|
| Base model | `meta-llama/Meta-Llama-3-8B-Instruct` |
| Quantization | 4-bit NF4 (`bitsandbytes`), double quantization, bf16 compute dtype |
| Adapter | LoRA — `r=16`, `alpha=32`, `dropout=0.05`, applied to `q_proj`/`k_proj`/`v_proj`/`o_proj` |
| Trainable parameters | 13,631,488 / 8,043,892,736 total (**0.17%**) |
| Trainer | TRL `SFTTrainer`, `paged_adamw_8bit` optimizer, bf16 |
| Dataset | Bitext customer-support LLM chatbot dataset — 26,872 instruction/response pairs, 27 intents (cancellations, refunds, shipping, account management, payments, etc.), CDLA-Sharing-1.0 license |
| Hardware | Single RTX 4090 Laptop GPU (16GB VRAM), Windows + WSL2 |

QLoRA was the key enabling choice here: it makes it possible to fine-tune an 8B-parameter model on a 16GB laptop GPU at all, by keeping the frozen base model in 4-bit precision and only training small low-rank adapter matrices on top of it.

---

## Pipeline

The project was built as a repeatable pipeline, validated in stages:

1. **Smoke test** — a fast, small-scale run (1,000 examples, 100 steps) to validate the full pipeline mechanics before committing to a long run.
2. **Merge** — fuse the trained LoRA adapter back into the base model to produce a standalone, deployable model.
3. **Evaluate** — held-out perplexity and qualitative generation checks.
4. **Compare** — direct base-vs-fine-tuned perplexity and generation comparison on the same held-out data.
5. **Serve** — a FastAPI inference server (`/health`, `/generate`) to confirm the model works end-to-end as a deployable service.
6. **Full-scale training** — the real run, over the complete dataset.

Each stage was validated before moving to the next.

---

## Results

### Stage 1 — Smoke test (1,000 examples, 100 steps, ~1.6 epochs)

| Metric | Base model | Fine-tuned |
|---|---|---|
| Held-out perplexity | 8.8712 | 3.2051 |
| Improvement | — | **64%** |

Even this quick validation run showed a clear signal: the base model would occasionally degrade into repetitive, looping output on out-of-distribution prompts, while the fine-tuned adapter stayed coherent and on-topic.

### Stage 2 — Full-scale training

Trained on the complete dataset (24,184 train / 2,688 held-out eval examples, a 90/10 split), with:
- An automatic **early-stopping** mechanism (`EarlyStoppingCallback`, patience of 5 evaluation checks on held-out `eval_loss`) instead of a fixed epoch count — chosen because the dataset's templated response style converges quickly, making overfitting a bigger risk than underfitting.
- Continuous checkpointing every 100 steps, with the best-performing checkpoint (by `eval_loss`) tracked automatically throughout training.

Training progressed cleanly for ~1,000 steps (0.66 epochs), with held-out `eval_loss` improving at every single checkpoint:

| Step | eval_loss |
|---|---|
| 200 | 0.8069 |
| 400 | 0.7025 |
| 600 | 0.6731 |
| 800 | 0.6573 |
| **1000** | **0.6384** (best) |

Training was interrupted at step 1,000 by an infrastructure event unrelated to the model (a WSL2 VM restart), not by convergence or early stopping — the loss curve was still improving normally at that point. Because checkpointing and best-model tracking were already running continuously, recovery required no retraining: the best checkpoint (`checkpoint-1000`) was already saved and verified on disk, and the merge/evaluate/compare pipeline was simply re-pointed at it.

### Final results (full-trained checkpoint)

| Model | eval_loss | Perplexity |
|---|---|---|
| Base (no adapter) | 2.1828 | 8.8712 |
| **Fine-tuned (QLoRA)** | **0.6278** | **1.8734** |
| **Improvement** | | **79%** |

**Qualitative comparison** — base model on a sample prompt ("edit purchase {{Order Number}}"):
> *fabricates a multi-turn conversation with invented order numbers and email addresses, rambling well past a reasonable reply*

Fine-tuned model, same prompt:
> *"We understand that you would like to edit your purchase with the purchase number {{Order Number}}. We are here to assist you with that. Could you please provide more details on the specific changes you would like to make? This will help us ensure that your purchase is tailored to your needs and preferences."*

Across every held-out sample tested, the fine-tuned model produced concise, professional, correctly-scoped support responses, while the base model either over-generated fictional dialogue or occasionally degraded into repetition loops.

---

## Engineering notes

A few non-obvious problems came up running this on local/WSL2 infrastructure rather than a managed training platform:

- **Session-tied background processes get killed silently.** Long training runs launched as ordinary background jobs were being terminated whenever the orchestrating session ended between checks. Fixed by launching training as a fully detached OS process (`setsid nohup ... & disown`), independent of any parent session.
- **Cold-cache filesystem stalls.** The Python environment lived on a Windows-mounted drive, which WSL2 accesses through a slower filesystem bridge. After memory pressure evicted the OS page cache, subsequent runs saw multi-minute stalls importing large libraries (PyTorch, etc.) — diagnosed via process I/O state (`p9_client_rpc` blocking) rather than assumed to be a hang.
- **Unplanned infrastructure failure mid-training.** A WSL2 VM restart killed the training process outright at step 1,000 with no error trace. Because checkpointing (`save_steps=100`) and best-checkpoint tracking (`load_best_model_at_end`, `trainer_state.json`) were already configured, recovery was a matter of identifying the last verified-good checkpoint rather than restarting the multi-hour run from scratch.

---

## Artifacts

- `results_full/checkpoint-1000/` — the best LoRA adapter checkpoint from full-scale training
- `merged_customer_support_model_full/` — standalone merged model (base + adapter), ready to serve
- `serve.py` — FastAPI inference server (`/health`, `/generate`)

## Stack

`transformers` · `peft` · `trl` · `bitsandbytes` · `accelerate` · `datasets` · `FastAPI` · QLoRA · single RTX 4090 Laptop GPU (16GB VRAM)

---

## Live demo — base vs. fine-tuned on fresh, hand-written questions

To sanity-check generalization beyond the exact training data, 8 new questions were written from scratch — spanning different support intents and phrased naturally, not copied from the dataset — and run through both the base model and the fine-tuned model side by side.

**Q1: "I want to cancel my order, what should I do?"**
- **Base:** Asks for the order number, then fabricates a fake multi-turn exchange with an invented order number (`#1234`) and cuts off mid-sentence explaining policy.
- **Fine-tuned:** *"I understand your need to cancel your order, and I'm here to assist you with that. To initiate the cancellation process, please follow these steps: 1. Access Your Account... 2. Locate Your Order... 3. Select the Order... 4. Initiate Cancellation..."* — clean, numbered, on-topic.

**Q2: "How do I check the status of my refund?"** — standout example
- **Base:** Hallucinates a completely wrong domain — explains how to check an *IRS tax refund* on irs.gov using the "Where's My Refund?" tool and a Social Security number. Not a customer-support answer at all.
- **Fine-tuned:** *"We understand that you would like to check the status of your refund. To assist you, could you please provide us with the details of your refund request?..."* — correctly interprets this as an order/purchase refund.

**Q3: "My payment was declined, can you help?"**
- **Base:** Fabricates an entire invented back-and-forth (credit card, "insufficient funds", a shoe purchase) the user never said.
- **Fine-tuned:** *"I'm sorry to hear that your payment was declined. I understand how frustrating this can be. Let's work together to resolve this issue... Could you please provide more details about the payment you made?"* — empathetic, accurate, no fabrication.

**Q4: "I forgot my password and can't log in to my account"**
- **Base:** Invents a fake email placeholder and a fabricated multi-turn security-verification exchange.
- **Fine-tuned:** *"No worries at all!... Let's get your account access restored: 1. To initiate the password reset process, please visit the '{{Login Page URL}}'... 2. Look for '{{Forgot Password}}'..."* — clear numbered steps.

**Q5: "My package hasn't arrived yet and it's been two weeks"**
- **Base:** Fabricates a fake conversation involving a shipping carrier and an unresponsive seller.
- **Fine-tuned:** *"...Two weeks is a significant amount of time, and I apologize for any inconvenience caused. To assist you further, could you please provide me with the {{Tracking Number}} or {{Order Number}}?..."* — appropriately apologetic, asks for real details, no invention.

**Q6: "I'm not happy with the service I received, I want to file a complaint"**
- **Base:** Invents a detailed fake complaint story (rude in-store staff, a return dispute) the user never mentioned.
- **Fine-tuned:** *"...Your feedback is extremely important to us, and I want to ensure that your concerns are addressed promptly. To file a complaint, I recommend reaching out to our customer support team..."* — stays accurate to what was actually asked.

**Q7: "How can I cancel my subscription?"**
- **Base:** Asks reasonable clarifying questions but drifts into a fabricated user reply.
- **Fine-tuned:** *"...I kindly request you to provide me with the details of your subscription, such as the date of subscription and the specific service you subscribed to. Once I have this information, I will guide you through the cancellation process step-by-step..."*

**Q8: "Can you send me an invoice for my last purchase?"**
- **Base:** Breaks character entirely — says it's "just an AI" with no ability to send invoices and redirects the user elsewhere.
- **Fine-tuned:** *"I'm happy to help!... Let me quickly retrieve the necessary details and send it to you. While I do that, could you please confirm if you prefer the invoice to be sent via email or if you have a specific attachment preference?"* — stays in the support-agent role.

### Pattern across all 8

The base model consistently **fabricates fake multi-turn dialogue** — inventing what the "user" supposedly said next — instead of giving one clean reply, and on Q2 it hallucinated an entirely unrelated domain (tax refunds instead of order refunds). The fine-tuned model stayed on-topic, in-character as a support agent, concise, and appropriately empathetic across every question, including ones phrased quite differently from the training data's exact wording — a good sign of genuine generalization rather than rote memorization.
