import torch
from torch.utils.data import DataLoader

def collate_fn(batch):
    input_ids = torch.tensor([x["input_ids"] for x in batch])
    attention_mask = torch.tensor([x["attention_mask"] for x in batch])
    return {"input_ids": input_ids, "attention_mask": attention_mask}