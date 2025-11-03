from pathlib import Path
from datasets import load_dataset
from transformers import GPT2Tokenizer
from itertools import islice
from datasets import Dataset
import json

# preprocess_path = "/mnt/e/datasets/hf-fineweb/preprocessed"
preprocess_path = "/mnt/e/datasets/hf-fineweb/micro"
batch_size = 10
max_token_length = 1024

# Load Dataset
data_path = "/mnt/e/datasets/hf-fineweb"
filenames = [
    "00000.jsonl.gz",
    # "00001.jsonl.gz",
    # "00002.jsonl.gz",
    # "00003.jsonl.gz",
    # "00004.jsonl.gz",
    # "00005.jsonl.gz",
    # "00006.jsonl.gz",
    # "00007.jsonl.gz",
    # "00008.jsonl.gz",
    # "00009.jsonl.gz",
    ]

dataset = load_dataset(
    "json",
    data_files=[str(Path(data_path) / filename) for filename in filenames],
    split="train",
    streaming=True
)

# Load Tokenizer
tokenizer = GPT2Tokenizer.from_pretrained('gpt2')
tokenizer.pad_token = "<PAD>"

# Batch Preprocess
def batch_iterator(dataset, batch_size):
    iterator = iter(dataset)
    while True:
        batch = list(islice(iterator, batch_size))
        if not batch:
            break
        yield batch

for i, batch in enumerate(batch_iterator(dataset, batch_size=batch_size)):
    texts = [x["text"] for x in batch]
    enc = tokenizer(
        texts,
        truncation=True,
        padding="max_length",
        max_length=max_token_length,
        return_tensors="pt"
    )
    ds = Dataset.from_dict(enc)
    # Save as JSONL
    ds.to_json(Path(preprocess_path) / f"chunk_{i:04d}.jsonl")
    print(f"Saved chunk {i}")
