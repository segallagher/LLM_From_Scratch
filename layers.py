import torch
import torch.nn as nn
import math

class FeedForward(nn.Module):
    def __init__(self, dim=512, feed=None):
        super().__init__()
        self.lin = nn.Linear(in_features=dim, out_features=dim)
    
    def forward(self, x):
        x = self.lin(x)
        return x

class MaskedSelfAttention(nn.Module):
    # Use Grouped-query attention, rotary embeddings
    def __init__(self, dim=512, num_heads=8):
        super().__init__()
        # self.attn = nn.MultiheadAttention(embed_dim=dim, num_heads=8, batch_first=True)
        assert dim % num_heads == 0

        self.embed_dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads

        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)

        self.out_proj = nn.Linear(dim, dim)
    
    def scaled_dot_product_attention(self, query, key, value, is_causal:bool=True, scale:int=None, enable_gqa:bool=False, dropout_p:float=0.0):
        # Scaled dot-product attention
        # https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html
        # L: Target sequence length
        # S: Source sequence length
        L, S = query.size(-2), key.size(-2)

        scale_factor = 1 / math.sqrt(query.size(-1)) if not scale else scale

        attn_bias = torch.zeros(L, S, dtype=query.dtype, device=query.device)

        if is_causal:
            # Not supporting manual attn_mask
            temp_mask = torch.ones(L, S, dtype=torch.bool, device=query.device).tril(diagonal=0)
            attn_bias.masked_fill_(temp_mask.logical_not(), float("-inf"))
        
        if enable_gqa:
            # Look more into this
            key = key.repeat_interleave(query.size(-3) // key.size(-3), -3)
            value = value.repeat_interleave(query.size(-3) // value.size(-3), -3)

        attn_weight = query @ key.transpose(-2, -1) * scale_factor
        attn_weight += attn_bias
        attn_weight = torch.softmax(attn_weight, dim=-1)
        attn_weight = torch.dropout(attn_weight, dropout_p, train=True)
        return attn_weight @ value

    def forward(self, x,):
        # Batch size, sequence length, embedding dimension
        B, T, C = x.size()

        # QKV projections
        query = self.q_proj(x).view(B, T, self.num_heads, self.head_dim).transpose(1,2)
        key = self.k_proj(x).view(B, T, self.num_heads, self.head_dim).transpose(1,2)
        value = self.v_proj(x).view(B, T, self.num_heads, self.head_dim).transpose(1,2)

        attn_output = self.scaled_dot_product_attention(query, key, value)
        attn_output = attn_output.transpose(1,2).reshape(B,T,C)
        output = self.out_proj(attn_output)
        return output
