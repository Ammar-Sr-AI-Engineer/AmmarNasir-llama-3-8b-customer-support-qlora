import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel


def generate(model, tokenizer, prompt, max_new_tokens=128):
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    output_ids = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=True,
        temperature=0.7,
        pad_token_id=tokenizer.eos_token_id,
    )
    return tokenizer.decode(output_ids[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)


def main():
    BASE_MODEL_ID = "meta-llama/Meta-Llama-3-8B-Instruct"
    ADAPTER_DIR = "./results_full/checkpoint-1000"

    # A fresh set of prompts spanning different support intents, phrased naturally
    # (not lifted from the training data), to check generalization beyond the
    # exact templated phrasing the model was trained on.
    QUESTIONS = [
        "I want to cancel my order, what should I do?",
        "How do I check the status of my refund?",
        "My payment was declined, can you help?",
        "I forgot my password and can't log in to my account",
        "My package hasn't arrived yet and it's been two weeks",
        "I'm not happy with the service I received, I want to file a complaint",
        "How can I cancel my subscription?",
        "Can you send me an invoice for my last purchase?",
    ]

    print(f"Loading tokenizer and base model ({BASE_MODEL_ID}) in 4-bit...")
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
    )

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_ID)
    tokenizer.pad_token = tokenizer.eos_token

    base_model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL_ID,
        quantization_config=bnb_config,
        device_map="auto",
    )

    print(f"Attaching LoRA adapter from {ADAPTER_DIR}...")
    model = PeftModel.from_pretrained(base_model, ADAPTER_DIR)
    model.eval()

    for i, question in enumerate(QUESTIONS):
        prompt = f"### Human: {question}### Assistant:"

        with model.disable_adapter():
            base_gen = generate(model, tokenizer, prompt)
        ft_gen = generate(model, tokenizer, prompt)

        print(f"\n=== Q{i + 1}: {question} ===")
        print(f"Base:       {base_gen.strip()}")
        print(f"Fine-tuned: {ft_gen.strip()}")


if __name__ == "__main__":
    main()
