import json
from tqdm import tqdm
from pathlib import Path

preprocess_path = "/mnt/e/datasets/hf-fineweb/preprocessed"

attention_lengths = []

# Replace 'data.jsonl' with your file path
with open(str(Path(preprocess_path) / "chunk_0003.jsonl"), "r") as f:
    for line in tqdm(f):
        item = json.loads(line)
        # assume 'attention_mask' is stored as a list of 0/1
        attention_mask = item["attention_mask"]
        attention_lengths.append(sum(attention_mask))

# Quick stats
print("Average token length:", sum(attention_lengths)/len(attention_lengths))
print("Max token length:", max(attention_lengths))
print("Median token length:", sorted(attention_lengths)[len(attention_lengths)//2])
