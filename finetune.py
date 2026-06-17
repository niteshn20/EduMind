"""
Fine-Tuning Script for Education Tutor Bot
Dataset: squad (Stanford Q&A dataset) from HuggingFace - FREE
Model:   google/flan-t5-small - FREE, runs on CPU
Run: python finetune.py
"""

from transformers import (
    T5ForConditionalGeneration,
    T5Tokenizer,
    TrainingArguments,
    Trainer,
    DataCollatorForSeq2Seq
)
from datasets import load_dataset
import torch

# ── Config ──────────────────────────────────────────────────────────────────
MODEL_NAME  = "google/flan-t5-small"
OUTPUT_DIR  = "./finetuned_model"
MAX_INPUT   = 512
MAX_TARGET  = 128   
BATCH_SIZE  = 4
EPOCHS      = 2
TRAIN_LIMIT = 500  # keep small for faster training on CPU

print("Loading tokenizer and model...")
tokenizer = T5Tokenizer.from_pretrained(MODEL_NAME)
model     = T5ForConditionalGeneration.from_pretrained(MODEL_NAME)

# ── Dataset: SQuAD ───────────────────────────────────────────────────────────
print("Loading SQuAD dataset...")
dataset = load_dataset("squad", split="train").select(range(TRAIN_LIMIT))

def preprocess(examples):
    inputs  = [
        f"Answer the question based on the context: {c}\nQuestion: {q}"
        for c, q in zip(examples["context"], examples["question"])
    ]
    targets = [
        a["text"][0] if a["text"] else "No answer"
        for a in examples["answers"]
    ]

    model_inputs = tokenizer(
        inputs,
        max_length=MAX_INPUT,
        truncation=True,
        padding="max_length"
    )
    labels = tokenizer(
        targets,
        max_length=MAX_TARGET,
        truncation=True,
        padding="max_length"
    )

    # Replace pad token id with -100 so loss ignores padding
    model_inputs["labels"] = [
        [(l if l != tokenizer.pad_token_id else -100) for l in label]
        for label in labels["input_ids"]
    ]
    return model_inputs

print("Preprocessing dataset...")
tokenized = dataset.map(preprocess, batched=True, remove_columns=dataset.column_names)
tokenized.set_format("torch")

# Split into train / eval
split   = tokenized.train_test_split(test_size=0.1)
train_d = split["train"]
eval_d  = split["test"]

# ── Data collator (tokenizer goes here, NOT in Trainer) ──────────────────────
data_collator = DataCollatorForSeq2Seq(tokenizer, model=model, padding=True)

# ── Training arguments ───────────────────────────────────────────────────────
training_args = TrainingArguments(
    output_dir                  = OUTPUT_DIR,
    num_train_epochs            = EPOCHS,
    per_device_train_batch_size = BATCH_SIZE,
    per_device_eval_batch_size  = BATCH_SIZE,
    eval_strategy               = "epoch",
    save_strategy               = "epoch",
    logging_steps               = 20,
    fp16                        = torch.cuda.is_available(),
    report_to                   = "none",
    load_best_model_at_end      = True,
)

# ── Trainer (no tokenizer argument in newer versions) ────────────────────────
trainer = Trainer(
    model         = model,
    args          = training_args,
    train_dataset = train_d,
    eval_dataset  = eval_d,
    data_collator = data_collator,   # tokenizer handled here instead
)

print("Starting fine-tuning... (this may take 20-40 mins on CPU)")
trainer.train()

# ── Save ─────────────────────────────────────────────────────────────────────
model.save_pretrained(OUTPUT_DIR)
tokenizer.save_pretrained(OUTPUT_DIR)
print(f"\n✅ Fine-tuning complete! Model saved to: {OUTPUT_DIR}")

# ── Quick Test ───────────────────────────────────────────────────────────────
print("\n--- Quick Test ---")
test_input = (
    "Answer the question based on the context: "
    "Photosynthesis is the process by which plants use sunlight, water and "
    "carbon dioxide to produce oxygen and energy in the form of sugar.\n"
    "Question: What do plants use to produce energy?"
)
inputs  = tokenizer(test_input, return_tensors="pt", max_length=MAX_INPUT, truncation=True)
outputs = model.generate(**inputs, max_length=64)
print("Q: What do plants use to produce energy?")
print("A:", tokenizer.decode(outputs[0], skip_special_tokens=True))
