"""
model.py -- a small GPT-style (decoder-only Transformer) language model.

The job of a language model is simple: given the characters so far, output a
probability for every possible next character. Generating text is just doing
that over and over, each time appending the character we picked.

How data flows through the network (T = sequence length, C = n_embd):

    ids (B, T)
      -> token embedding + position embedding        (B, T, C)
      -> N x Block:  x = x + Attention(LayerNorm(x))
                     x = x + MLP(LayerNorm(x))
      -> final LayerNorm
      -> linear layer to vocab_size                  (B, T, vocab_size)  = "logits"

"B" is the batch size: how many sequences we process in parallel.
"""

import os

import torch
import torch.nn as nn
import torch.nn.functional as F

from config import Config


class CausalSelfAttention(nn.Module):
    """Multi-head self-attention where each position can only look at the past.

    Each position makes three vectors: a query ("what am I looking for?"),
    a key ("what do I contain?") and a value ("what do I hand over if chosen?").
    Position t compares its query to the keys of positions 0..t, turns the
    scores into weights with softmax, and takes a weighted average of the values.
    "Multi-head" means we do this several times in parallel with smaller
    vectors, so different heads can learn to look for different things.
    """

    def __init__(self, cfg):
        super().__init__()
        assert cfg.n_embd % cfg.n_head == 0, "n_embd must be divisible by n_head"
        self.n_head = cfg.n_head
        self.head_dim = cfg.n_embd // cfg.n_head
        self.qkv = nn.Linear(cfg.n_embd, 3 * cfg.n_embd)   # one matrix makes q, k and v together
        self.proj = nn.Linear(cfg.n_embd, cfg.n_embd)      # mixes the heads back together
        self.attn_dropout = cfg.dropout
        self.resid_dropout = nn.Dropout(cfg.dropout)

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(C, dim=2)               # three tensors of shape (B, T, C)

        # Split C into n_head pieces and move the head axis next to the batch axis:
        # (B, T, C) -> (B, n_head, T, head_dim)
        q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.head_dim).transpose(1, 2)

        # PyTorch's fused attention. With is_causal=True it applies the causal mask
        # for us: position t may not see positions after t. By hand, this is:
        #     scores = q @ k.transpose(-2, -1) / sqrt(head_dim)
        #     scores = scores.masked_fill(upper_triangle, -inf)
        #     y = softmax(scores) @ v
        y = F.scaled_dot_product_attention(
            q, k, v,
            dropout_p=self.attn_dropout if self.training else 0.0,
            is_causal=True,
        )

        y = y.transpose(1, 2).contiguous().view(B, T, C)    # glue the heads back together
        return self.resid_dropout(self.proj(y))


class MLP(nn.Module):
    """Per-position feed-forward network: expand 4x, GELU, shrink back.

    Attention moves information *between* positions; the MLP then processes each
    position on its own.
    """

    def __init__(self, cfg):
        super().__init__()
        self.fc = nn.Linear(cfg.n_embd, 4 * cfg.n_embd)
        self.act = nn.GELU()
        self.proj = nn.Linear(4 * cfg.n_embd, cfg.n_embd)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x):
        return self.drop(self.proj(self.act(self.fc(x))))


class Block(nn.Module):
    """One Transformer block: attention, then MLP, each wrapped in a residual connection.

    "x = x + something(x)" is a residual connection. It lets the original signal
    flow straight through, which makes deep networks much easier to train.
    LayerNorm rescales activations before each sub-layer to keep numbers stable.
    """

    def __init__(self, cfg):
        super().__init__()
        self.ln1 = nn.LayerNorm(cfg.n_embd)
        self.attn = CausalSelfAttention(cfg)
        self.ln2 = nn.LayerNorm(cfg.n_embd)
        self.mlp = MLP(cfg)

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x


class GPT(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        assert cfg.vocab_size > 0, "cfg.vocab_size must be set (take it from the tokenizer)"
        self.cfg = cfg

        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.n_embd)   # character id -> vector
        self.pos_emb = nn.Embedding(cfg.block_size, cfg.n_embd)   # position 0..block_size-1 -> vector
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layer)])
        self.ln_f = nn.LayerNorm(cfg.n_embd)
        self.head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)

        # Weight tying: the layer that turns vectors back into character scores
        # reuses the embedding table. Fewer parameters, and it usually helps.
        self.head.weight = self.tok_emb.weight

        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module):
        """Start with small random numbers so early training is stable."""
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx, targets=None):
        """idx: (B, T) integer ids. targets: (B, T) the *next* id at each position.

        Returns (logits, loss). `logits` has shape (B, T, vocab_size): one score
        per possible next character at every position. `loss` is None unless
        targets are given; then it is the cross-entropy, i.e. how surprised the
        model was by the true next characters (lower is better).
        """
        B, T = idx.shape
        assert T <= self.cfg.block_size, f"sequence length {T} exceeds block_size {self.cfg.block_size}"

        pos = torch.arange(T, device=idx.device)                 # 0, 1, ..., T-1
        x = self.drop(self.tok_emb(idx) + self.pos_emb(pos))     # (B, T, C)
        for block in self.blocks:
            x = block(x)
        x = self.ln_f(x)
        logits = self.head(x)                                    # (B, T, vocab_size)

        loss = None
        if targets is not None:
            # cross_entropy wants (N, classes) and (N,), so flatten batch and time together
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=0.8, top_k=20, stop_token=None):
        """Extend `idx` (shape (B, T)) by up to `max_new_tokens` new ids.

        temperature: below 1 = safer/more repetitive, above 1 = more random.
                     0 means always pick the single most likely character.
        top_k:       only sample from the k most likely characters (None = no limit).
        stop_token:  an id (for us: the newline) that ends generation as soon as it
                     is produced. It is included in the returned ids.
        """
        was_training = self.training
        self.eval()                                              # turn dropout off

        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.cfg.block_size:]             # crop to the context window
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :]                            # only the last position matters

            if temperature <= 0:
                idx_next = torch.argmax(logits, dim=-1, keepdim=True)
            else:
                logits = logits / temperature
                if top_k is not None and top_k > 0:
                    k = min(top_k, logits.size(-1))
                    kth_best = torch.topk(logits, k).values[:, [-1]]
                    logits = logits.masked_fill(logits < kth_best, float("-inf"))
                probs = F.softmax(logits, dim=-1)
                idx_next = torch.multinomial(probs, num_samples=1)

            idx = torch.cat([idx, idx_next], dim=1)
            if stop_token is not None and bool((idx_next == stop_token).all()):
                break

        if was_training:
            self.train()
        return idx


# ---------------------------------------------------------------- checkpoints
def save_checkpoint(model, path):
    """Save the weights plus the settings needed to rebuild the same network."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    torch.save({"model_args": model.cfg.model_args(), "model_state": model.state_dict()}, path)


def load_checkpoint(path, device="cpu"):
    """Rebuild a GPT from a checkpoint. Returns (model, model_args)."""
    ckpt = torch.load(path, map_location=device, weights_only=True)
    args = ckpt["model_args"]
    model = GPT(Config(**args))
    model.load_state_dict(ckpt["model_state"])
    model.to(device)
    return model, args
