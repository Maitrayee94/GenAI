import torch
from transformers import pipeline, set_seed

# Set seed
set_seed(42)

# 1. Load GPT-2
print("Initializing GPT-2...")
generator = pipeline(
    "text-generation",
    model="gpt2",
    device_map="auto",
    model_kwargs={
        "dtype": torch.float16 if torch.cuda.is_available() else torch.float32
    }
)

# 2. Use a fixed prompt (instead of dataset)
prompt = (
    "Hi, how are you doing today? I was thinking about going out for dinner "
    "but I am not sure where to go. Do you have any suggestions for a good place "
    "to eat nearby that has a nice atmosphere and good food?"
)

print(f"\n{'='*20} PROMPT {'='*20}")
print(prompt)
print(f"{'='*48}\n")

# 3. Strategies
strategies = [
    ("Greedy Search", {"do_sample": False}),
    ("Beam Search", {"num_beams": 5, "early_stopping": True}),
    ("Top-K Sampling", {"do_sample": True, "top_k": 50, "temperature": 0.7}),
    ("Top-P Sampling", {"do_sample": True, "top_p": 0.9, "temperature": 0.8})
]

# 4. Generate outputs
for name, params in strategies:
    print(f"Generating with {name}...")

    output = generator(
        prompt,
        max_new_tokens=50,
        pad_token_id=50256,
        clean_up_tokenization_spaces=True,
        **params
    )

    completion = output[0]["generated_text"][len(prompt):].strip()

    print(f"\n[{name}]:\n{completion}\n")
    