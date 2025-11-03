import torch
import torch.nn as nn
from torch.optim import Adam
from model import Model
from transformers import GPT2Tokenizer
from datasets import load_dataset
from torch.utils.data import DataLoader
from pathlib import Path
from tqdm import tqdm
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

# Hyperparam
LR = 3e-4
MAX_EPOCHS = 20

# Paths
CACHE_LOCATION = "/mnt/e/datasets/cache"
CKPT_LOCATION = "./checkpoints/llm"
MODEL_OUTPUT_PATH = "./models/llm"
DATA_PATH = "/mnt/e/datasets/hf-fineweb/micro/chunk_0000.jsonl"
PLOT_PATH = "./plot.png"

# Setup
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

tokenizer = GPT2Tokenizer.from_pretrained('gpt2')
tokenizer.pad_token = "<PAD>"

vocab_size = tokenizer.vocab_size
pad_token_id = tokenizer.pad_token_id

model = Model(dim=512, pad_token_id=pad_token_id, vocab_size=tokenizer.vocab_size).to(device)

criterion = nn.CrossEntropyLoss(ignore_index=pad_token_id)
optimizer = Adam(model.parameters(), lr=LR)

# Data Loader
dataset = load_dataset(
    "json",
    data_files=[DATA_PATH],
    split="train",
    streaming=True
)

def collate_fn(batch):
    input_ids = torch.tensor([x["input_ids"] for x in batch])
    attention_mask = torch.tensor([x["attention_mask"] for x in batch])
    return {"input_ids": input_ids, "attention_mask": attention_mask}

train_loader = DataLoader(
    dataset,
    batch_size=8,
    collate_fn=collate_fn,
)

# Store weight and gradient norms across epochs
columns = [
    'Max_Gradient', 'Min_Gradient', 'Norm_Gradient',
    'Max_Weight', 'Min_Weight', 'Norm_Weight'
    ]
model_training_data = pd.DataFrame(columns=columns)

# Training loop
print(f"Starting Training on {device}")
for epoch in range(MAX_EPOCHS):
    model.train() # Switches model mode

    # Initialize lists to store norms for this epoch
    epoch_weight_norms = []
    epoch_gradient_norms = []

    loop = tqdm(
        train_loader,
        desc=f"Epoch {epoch+1}/{MAX_EPOCHS}",
        leave=True,
    )
    
    # Initialize variables to store stats for the current epoch
    max_grad = float('-inf')
    min_grad = float('inf')
    grad_norm = 0.0

    max_param = float('-inf')
    min_param = float('inf')
    param_norm = 0.0

    for batch in loop:
        input_ids = batch["input_ids"].to(device)
        targets = input_ids.clone()

        optimizer.zero_grad()

        # Forward pass
        logits = model(input_ids)

        # Shift logits and targets for next-token prediction
        shift_logits = logits[:, :-1, :].contiguous()
        shift_labels = targets[:,1:].contiguous()

        #Compute loss
        loss = criterion(
            shift_logits.view(-1, shift_logits.size(-1)),
            shift_labels.view(-1)
        )

        # Backward + clip weights+ optimize
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        # Check loss for NaNs or Infs
        if torch.isnan(loss) or torch.isinf(loss):
            print(f"NaN or Inf in loss at epoch {epoch+1}")

        # Check gradients for NaNs or Infs
        for name, param in model.named_parameters():
            if param.grad is not None:
                if torch.isnan(param.grad).any() or torch.isinf(param.grad).any():
                    print(f"NaN or Inf in gradient of {name} at epoch {epoch+1}")
            
        # Track weights and gradients for each layer
        for name, param in model.named_parameters():
            if param.grad is not None:
                # Get max, min, and norm of gradients
                max_grad = max(max_grad, torch.max(param.grad).item())
                min_grad = min(min_grad, torch.min(param.grad).item())
                grad_norm += param.grad.norm().item() ** 2  # Sum of norms squared for later use

                # Get max, min, and norm of parameter values
                max_param = max(max_param, torch.max(param.data).item())
                min_param = min(min_param, torch.min(param.data).item())
                param_norm += param.data.norm().item() ** 2  # Sum of norms squared for later use
            else:
                print("PARAM IS NONE")
        
        # Calculate the total norm for gradients and parameters (L2 norm)
        grad_norm = grad_norm ** 0.5
        param_norm = param_norm ** 0.5

        loop.set_postfix(loss=loss.item())

        
    # Store the epoch-level metrics
    epoch_df = pd.DataFrame([[max_grad,min_grad,grad_norm,max_param,min_param,param_norm]], columns=columns)
    model_training_data = pd.concat(
        [
            model_training_data,
            epoch_df
        ],
        ignore_index=True
    )

    Path(CKPT_LOCATION).mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), str(Path(CKPT_LOCATION) / f"modelckpt_{epoch+1}.pt"))

Path(MODEL_OUTPUT_PATH).mkdir(parents=True, exist_ok=True)
torch.save(model.state_dict(), str(Path(MODEL_OUTPUT_PATH) / "llm_model.pt"))

# Create an array representing epoch numbers (row numbers)
epochs = np.arange(1, len(model_training_data) + 1)

# Plot all metrics
fig, axes = plt.subplots(3, 2, figsize=(14, 10))

# Max Gradients
axes[0, 0].plot(epochs, model_training_data["Max_Gradient"], label='Max Grad', color='b')
axes[0, 0].set_title('Max Gradients')
axes[0, 0].set_xlabel('Epoch')
axes[0, 0].set_ylabel('Max Gradient')
axes[0, 0].grid(True)

# Min Gradients
axes[0, 1].plot(epochs, model_training_data["Min_Gradient"], label='Min Grad', color='r')
axes[0, 1].set_title('Min Gradients')
axes[0, 1].set_xlabel('Epoch')
axes[0, 1].set_ylabel('Min Gradient')
axes[0, 1].grid(True)

# Gradient Norm
axes[1, 0].plot(epochs, model_training_data["Norm_Gradient"], label='Grad Norm', color='g')
axes[1, 0].set_title('Gradient Norm')
axes[1, 0].set_xlabel('Epoch')
axes[1, 0].set_ylabel('Gradient Norm')
axes[1, 0].grid(True)

# Max Parameters
axes[1, 1].plot(epochs, model_training_data["Max_Weight"], label='Max Param', color='c')
axes[1, 1].set_title('Max Weight')
axes[1, 1].set_xlabel('Epoch')
axes[1, 1].set_ylabel('Max Weight')
axes[1, 1].grid(True)

# Min Parameters
axes[2, 0].plot(epochs, model_training_data["Min_Weight"], label='Min Param', color='m')
axes[2, 0].set_title('Min Weight')
axes[2, 0].set_xlabel('Epoch')
axes[2, 0].set_ylabel('Min Weight')
axes[2, 0].grid(True)

# Parameter Norm
axes[2, 1].plot(epochs, model_training_data["Norm_Weight"], label='Param Norm', color='y')
axes[2, 1].set_title('Weight Norm')
axes[2, 1].set_xlabel('Epoch')
axes[2, 1].set_ylabel('Weight Norm')
axes[2, 1].grid(True)

# Adjust layout for better spacing
plt.tight_layout()

# Show the plots
plt.savefig(PLOT_PATH)
plt.close()

# # Plot gradient
# # Plotting the results after all epochs
# plt.figure(figsize=(12, 6))

# # Plot weight norms (if you want to check the weights' magnitudes over epochs)
# plt.subplot(1, 2, 1)
# plt.plot(range(len(weight_norms[0])), [sum(norms) for norms in weight_norms], label="Weight Norms")
# plt.xlabel('Epoch')
# plt.ylabel('Weight Norms (Sum)')
# plt.title('Weight Norms Across Epochs')
# plt.grid(True)

# # Plot gradient norms (if you want to check gradient magnitudes over epochs)
# plt.subplot(1, 2, 2)
# plt.plot(range(len(gradient_norms[0])), [sum(norms) for norms in gradient_norms], label="Gradient Norms")
# plt.xlabel('Epoch')
# plt.ylabel('Gradient Norms (Sum)')
# plt.title('Gradient Norms Across Epochs')
# plt.grid(True)

# plt.tight_layout()
# plt.show()

# TODO
# Make smaller dataset to run on
# Save model every epoch
# learning rate scheduler?
# Earlystopping?




# print(model)
# total_params = sum(p.numel() for p in model.parameters())
# print(f"Total number of parameters: {total_params}")