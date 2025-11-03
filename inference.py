import torch
from transformers import GPT2Tokenizer
from pathlib import Path
from model import Model

# Param
# MODEL_PATH = "./models/llm/llm_model.pt"
MODEL_PATH = "./checkpoints/llm/modelckpt_20.pt"
PROMPT = """The meaning of life is"""
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
max_token_length = 1024

print(f"Running on {device}")

# Load tokenizer
tokenizer = GPT2Tokenizer.from_pretrained('gpt2')
tokenizer.pad_token = "<PAD>"  # Remove in future iterations
pad_token_id = tokenizer.pad_token_id
vocab_size = tokenizer.vocab_size

# Create model
model = Model(dim=512, pad_token_id=pad_token_id, vocab_size=tokenizer.vocab_size).to(device)

# Load model weights
state_dict = torch.load(MODEL_PATH, map_location=device)
model.load_state_dict(state_dict)
model.eval()

# Prepare prompt
inputs = tokenizer(
    PROMPT,
    truncation=True,
    padding="max_length",
    max_length=max_token_length,
    return_tensors="pt"
)
input_ids = inputs["input_ids"].to(device)

# Inference
output = model.generate(
    input_ids,
    max_length=50,
    decoding_strategy="top_p",
    top_p=0.9,
    temperature=1,
)
generated_text = tokenizer.decode(output[0], skip_special_tokens=True)
print(generated_text)