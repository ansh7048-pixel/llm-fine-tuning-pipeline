"""Academic practice project: LLM LoRA fine-tuning pipeline starter.
Config + data formatting demo. Real training needs GPU + HF libraries.
"""

CONFIG = {
    "base_model": "small-open-llm (example)",
    "method": "QLoRA",
    "quantisation": "4-bit",
    "lora_rank": 16,
    "lora_alpha": 32,
    "lora_dropout": 0.05,
    "target_modules": ["q_proj", "v_proj"],
    "learning_rate": 2e-4,
    "epochs": 3,
    "batch_size": 4,
}

def format_instruction(instruction, response):
    return f"### Instruction:\n{instruction}\n\n### Response:\n{response}"

if __name__ == "__main__":
    print(CONFIG)
    sample = format_instruction("Explain fraud detection in one line.", "Fraud detection flags unusual transactions for review.")
    print(sample)
    # Next: load dataset with datasets, tokenise, wrap model with PEFT LoRA,
    # train with TRL SFTTrainer, evaluate, merge adapter and export.
