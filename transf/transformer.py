import torch
from torch import nn
import torch.nn.functional as F


class TransformerLM(nn.Module):
    def __init__(self, num_tokens, max_seq_len, dim=512, depth=6, heads=8, causal=True,
                 num_output_tokens=None):
        super().__init__()
        if not causal:
            raise ValueError("Slice prediction requires causal attention.")
        self.max_seq_len = max_seq_len


        self.token_embedding = nn.Embedding(num_tokens, dim)

        self.position_embedding = nn.Embedding(max_seq_len, dim)


        layer = nn.TransformerEncoderLayer(
            d_model=dim, nhead=heads, dim_feedforward=4 * dim,
            dropout=0.1, activation="gelu", batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, depth, norm=nn.LayerNorm(dim),
                                             enable_nested_tensor=False)

        for parameter in self.encoder.parameters():
            if parameter.dim() > 1:
                nn.init.xavier_uniform_(parameter)

        self.output = nn.Linear(dim, num_tokens if num_output_tokens is None else num_output_tokens)

    def forward(self, tokens, mask=None):

        length = tokens.shape[1]
        if not 0 < length <= self.max_seq_len:
            raise ValueError(f"Invalid sequence length: {length}")
        positions = torch.arange(length, device=tokens.device)
        hidden = self.token_embedding(tokens) + self.position_embedding(positions)


        causal_mask = torch.ones(length, length, dtype=torch.bool,
                                 device=tokens.device).triu(1)

        hidden = self.encoder(hidden, mask=causal_mask,
                              src_key_padding_mask=None if mask is None else ~mask)

        return self.output(hidden)

    @torch.no_grad()
    def forward_cached(self, tokens, cache=None, mask=None):
        if self.training:
            raise RuntimeError('KV cache is only used in evaluation mode.')
        if cache is not None and len(cache) != len(self.encoder.layers):
            raise ValueError('Expected one KV cache per transformer layer.')

        bs, length = tokens.shape
        past_length = 0 if cache is None else cache[0][0].shape[2]
        total_length = past_length + length
        if length == 0 or total_length > self.max_seq_len:
            raise ValueError(f'Invalid sequence length: {total_length}')
        if mask is not None and mask.shape != (bs, total_length):
            raise ValueError('Expected a mask for all cached and new tokens.')

        ### continue positions after the cached tokens
        positions = torch.arange(past_length, total_length, device=tokens.device)
        hidden = self.token_embedding(tokens) + self.position_embedding(positions)

        ### one new token can see the whole cache; multiple tokens need a causal mask
        attention_mask = None
        if mask is not None or (past_length > 0 and length > 1):
            key_positions = torch.arange(total_length, device=tokens.device)
            attention_mask = key_positions[None, :] <= positions[:, None]
            attention_mask = attention_mask[None, None, :, :]
            if mask is not None:
                attention_mask = attention_mask & mask[:, None, None, :]
        is_causal = past_length == 0 and attention_mask is None

        new_cache = []
        for idx, layer in enumerate(self.encoder.layers):
            attention = layer.self_attn
            head_dim = attention.embed_dim // attention.num_heads

            ### use the same attention weights as in training
            normalized = layer.norm1(hidden)
            query, key, value = F.linear(
                normalized, attention.in_proj_weight, attention.in_proj_bias,
            ).chunk(3, dim=-1)
            query = query.reshape(bs, length, attention.num_heads, head_dim).transpose(1, 2)
            key = key.reshape(bs, length, attention.num_heads, head_dim).transpose(1, 2)
            value = value.reshape(bs, length, attention.num_heads, head_dim).transpose(1, 2)

            ### keep previous keys and values, and add the new ones
            if cache is not None:
                key = torch.cat([cache[idx][0], key], dim=2)
                value = torch.cat([cache[idx][1], value], dim=2)
            new_cache.append((key, value))

            attended = F.scaled_dot_product_attention(
                query, key, value, attn_mask=attention_mask,
                dropout_p=0.0, is_causal=is_causal,
            )
            attended = attended.transpose(1, 2).reshape(bs, length, attention.embed_dim)
            hidden = hidden + layer.dropout1(attention.out_proj(attended))

            ### same feed forward weights as in training
            feedforward = layer.linear1(layer.norm2(hidden))
            ### match the GELU approximation used by PyTorch's fused CUDA encoder
            fused_gelu = (hidden.is_cuda and attention.num_heads % 2 == 0
                          and torch.backends.mha.get_fastpath_enabled()
                          and not torch.is_autocast_enabled())
            activated = F.gelu(feedforward, approximate='tanh') if fused_gelu else layer.activation(feedforward)
            feedforward = layer.linear2(layer.dropout(activated))
            hidden = hidden + layer.dropout2(feedforward)

        hidden = self.encoder.norm(hidden)
        return self.output(hidden), new_cache
