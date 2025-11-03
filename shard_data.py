from datasets import load_dataset
import json, gzip

dataset = load_dataset("json", data_files="/mnt/e/datasets/hf-fineweb/*.jsonl.gz", split="train", streaming=True)

shard_size = 300_000  # number of examples per shard
shard_id = 0
buffer = []

print("Starting sharding")
for i, example in enumerate(dataset):
    text = example.get("text")
    if not text:
        continue
    buffer.append({"text": text})

    if len(buffer) >= shard_size:
        out_path = f"/mnt/e/datasets/hf-fineweb/shards/shard_{shard_id:02d}.jsonl.gz"
        with gzip.open(out_path, "wt") as f:
            for ex in buffer:
                f.write(json.dumps(ex) + "\n")
        print(f"Saved {out_path}")
        shard_id += 1
        buffer = []
