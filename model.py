import torch
import torch.nn as nn

from layers import FeedForward, MaskedSelfAttention

# normalize with RMSNorm
# residual before normalize and add back after attention
class TransformerBlock(nn.Module):
    def __init__(self, dim=512):
        super().__init__()
        self.ln1 = nn.LayerNorm(dim)
        self.msa = MaskedSelfAttention(dim)
        self.ln2 = nn.LayerNorm(dim)
        self.ff = FeedForward(dim)
    
    def forward(self, x):
        # Sublayer 1
        residual = x
        x = self.ln1(x)
        x = self.msa(x)
        x = x + residual

        # Sublayer 2
        residual = x
        x = self.ln2(x)
        x = self.ff(x)
        x = x + residual
        return x
    

class Model(nn.Module):
    def __init__(self, vocab_size:int, pad_token_id:int, dim:int=512):
        super().__init__()
        #tokenize
        self.embed = nn.Embedding(num_embeddings=vocab_size, embedding_dim=dim, padding_idx=pad_token_id)
        self.trans1 = TransformerBlock(dim)
        self.trans2 = TransformerBlock(dim)
        #LM HEAD
        self.lm_head = nn.Linear(dim, vocab_size)
        # get most likely token (default method) (this is for the softmax after the final transformer)

    def forward(self, token_ids):
        x = self.embed(token_ids)
        x = self.trans1(x)
        x = self.trans2(x)
        logits = self.lm_head(x)
        return logits
    
    def generate(self, input_ids, max_length=50,
                 decoding_strategy="top_k", top_k=50, top_p=0.9, temperature=1.0
                ):
        device = input_ids.device
        generated = input_ids # (batch_size, seq_len)

        for _ in range(max_length):
            logits = self(generated) # (batch_size, seq_len, vocab_size)
            logits = logits[:, -1, :] / temperature # Get logits for last token, apply temperature

            if decoding_strategy == "greedy":
                next_token = torch.argmax(logits, dim=-1)
            elif decoding_strategy == "top_k":
                top_k_values, top_k_indicies = torch.topk(logits, top_k, dim=-1)
                probs = torch.nn.functional.softmax(top_k_values, dim=-1)
                next_token = top_k_indicies.gather(-1, torch.multinomial(probs, 1))
            elif decoding_strategy == "top_p":
                sorted_logits, sorted_indicies = torch.sort(logits, descending=True, dim=-1)
                cumulative_probs = torch.cumsum(torch.nn.functional.softmax(sorted_logits, dim=-1), dim=-1)

                # Remove tokens where cumsum > top_p
                sorted_indicies_to_remove = cumulative_probs > top_p
                sorted_logits[sorted_indicies_to_remove] = -float('Inf')
                # Generate probability
                probs = torch.nn.functional.softmax(sorted_logits, dim=-1)
                # Sample probability
                next_token = torch.multinomial(probs, 1)
                # Map chosen index to original index
                next_token = sorted_indicies.gather(-1, next_token)
            else:
                raise ValueError(f"Unknown decoding strategy: {decoding_strategy}")
        
            # Append generated token to input sequence
            # (batch_size, seq_len+1)
            generated = torch.cat((generated, next_token), dim=1)

            # End loop if token is end of text token
        return generated
