from tokenizers import Tokenizer, models, pre_tokenizers, trainers, normalizers
from tokenizers.normalizers import NFKC, Sequence, Replace, Strip
from pathlib import Path
from datasets import load_dataset
import time
import os

vocab_size = 50_000
text_key = "text"
models_dir = "models"

# Initialize tokenizer and trainer
trainer = trainers.BpeTrainer(
    vocab_size=vocab_size,
    min_frequency=2,
    special_tokens=["[PAD]", "[UNK]", "[BOS]", "[EOS]"],
    show_progress=True
)

shards_dir = "/mnt/e/datasets/hf-fineweb/shards"
shard_paths = [str(Path(shards_dir) / filename) for filename in os.listdir(shards_dir)]

tokenizer = None
ckpt_dir = "checkpoints"
print(os.getcwd())

def dataset_iterator(ds, text_key="text"):
    for example in ds:
        if text_key in example and example[text_key]:
            yield example[text_key]

for i, shard in enumerate(shard_paths):
    print(f"Training on shard: {shard}")
    # Set tokenizer
    if tokenizer is None:
        tokenizer = Tokenizer(models.BPE())
        tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
        tokenizer.normalizer = Sequence(
            [
                NFKC(),
                Replace("“", "\""),
                Replace("”", "\""),
                Replace("‘", "'"),
                Replace("’", "'"),
                Strip(),
            ]
        )
    else:
        # reload previous tokenizer vocab
        tokenizer = Tokenizer.from_file(str(Path(ckpt_dir) / "tokenizer" / f"tokenizer_{i-1}.json"))
    # Read data
    
    dataset = load_dataset(
        "json",
        data_files=shard,
        split="train",
        streaming=True
    )
    # Train tokenizer
    tokenizer.train_from_iterator(dataset_iterator(dataset), trainer=trainer)
    # Save tokenizer
    tokenizer.save(str(Path(ckpt_dir) / "tokenizer" / f"tokenizer_{i}.json"))
# Save final tokenizer
tokenizer.save("models/tokenizer/tokenizer_final.json")

# #Train tokenizer
# file_path = "/mnt/e/datasets/hf-fineweb/*.jsonl.gz"

# dataset = load_dataset(
#     "json",
#     data_files=file_path,
#     split="train",
#     streaming=True
# )

# # Text iterator with checkpoints
# def text_iterator(dataset):
#     for example in dataset:
#         text=example.get(text_key)
#         if not text:
#             continue
#         yield text
#         # count += 1
#         # if count % save_every == 0:
#         #     ckpt_path = Path(checkpoint_dir) / "tokenizer" / f"tokenizer_ckpt_{count//save_every:03d}.json"
#         #     tokenizer.save(str(ckpt_path))
#         #     print(f"\n Saved tokenizer checkpoint: {ckpt_path}\n")

# # Train Tokenizer
# print("Starting Tokenizer training...")
# start_time = time.time()

# tokenizer.train_from_iterator(text_iterator(dataset), trainer=trainer)

# # save final tokenizer
# final_path = Path(models_dir) / "tokenizer" / "tokenizer_final.json"
# tokenizer.save(str(final_path))

# elapsed = (time.time() - start_time) / 60
# print(f"Training complete in {elapsed:.2f} min")
# print(f"Final tokenizer saved to {final_path}")

# # How to load complete tokenizer
# # from tokenizers import Tokenizer
# # tokenizer = Tokenizer.from_file(<path>)

# # How to restart tokenizer from checkpoint
# # from tokenizers import Tokenizer
# # tokenizer = Tokenizer.from_file(<path-to-checkpoint>)
# # tokenizer.train_from_iterator(text_iterator(dataset), trainer=trainer)
