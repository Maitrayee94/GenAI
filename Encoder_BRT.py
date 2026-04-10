import numpy as np
import evaluate
import torch
from datasets import load_dataset
from transformers import (
    AutoTokenizer, 
    AutoModelForSequenceClassification, 
    TrainingArguments, 
    Trainer,
    DataCollatorWithPadding
)

# 1. Load the IMDB Data
print("Loading IMDB dataset...")
dataset = load_dataset("imdb")

# SPEED OPTIMIZATION: Use a subset for faster local execution
# Here we take 2,000 for training and 500 for testing to finish in minutes, not hours.
train_subset = dataset["train"].shuffle(seed=42).select(range(2000))
test_subset = dataset["test"].shuffle(seed=42).select(range(500))

# 2. Preprocess
model_checkpoint = "distilbert-base-uncased"
tokenizer = AutoTokenizer.from_pretrained(model_checkpoint)

def preprocess_function(examples):
    return tokenizer(examples["text"], truncation=True)

print("Tokenizing dataset...")
# Optimized Map: remove_columns reduces memory overhead
tokenized_train = train_subset.map(preprocess_function, batched=True, remove_columns=["text"])
tokenized_test = test_subset.map(preprocess_function, batched=True, remove_columns=["text"])

data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

# 3. Define Metric
accuracy_metric = evaluate.load("accuracy")

def compute_metrics(eval_pred):
    predictions, labels = eval_pred
    predictions = np.argmax(predictions, axis=1)
    return accuracy_metric.compute(predictions=predictions, references=labels)

# 4. Train
model = AutoModelForSequenceClassification.from_pretrained(model_checkpoint, num_labels=2)

training_args = TrainingArguments(
    output_dir="./distilbert_sentiment_results",
    learning_rate=2e-5,
    per_device_train_batch_size=16,
    per_device_eval_batch_size=16,
    num_train_epochs=1,
    weight_decay=0.01,
    eval_strategy="epoch",
    save_strategy="epoch",
    load_best_model_at_end=True,
    report_to="none",
    # SPEED OPTIMIZATION: Mixed precision (fp16) makes training ~2x faster on GPUs
    fp16=torch.cuda.is_available(), 
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_train,
    eval_dataset=tokenized_test,
    processing_class=tokenizer,
    data_collator=data_collator,
    compute_metrics=compute_metrics,
)

print("Starting optimized training...")
trainer.train()

# 5. Evaluate
print("Evaluating...")
eval_results = trainer.evaluate()
print(f"Final Test Accuracy: {eval_results['eval_accuracy']:.4f}")