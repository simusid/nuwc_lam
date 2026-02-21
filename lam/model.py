import math
from dataclasses import dataclass
from typing import Tuple

import torch
import torch.nn as nn


@dataclass
class ModelConfig:
    vocab_size: int = 2048
    d_model: int = 512
    n_heads: int = 8
    n_layers: int = 8
    dropout: float = 0.1
    max_seq_len: int = 2048


class DualCodebookTransformer(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.tok1_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.tok2_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.pos_emb = nn.Embedding(cfg.max_seq_len, cfg.d_model)
        self.drop = nn.Dropout(cfg.dropout)

        layer = nn.TransformerEncoderLayer(
            d_model=cfg.d_model,
            nhead=cfg.n_heads,
            dim_feedforward=4 * cfg.d_model,
            dropout=cfg.dropout,
            batch_first=True,
            activation="gelu",
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=cfg.n_layers)
        self.ln_f = nn.LayerNorm(cfg.d_model)

        self.head1 = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.head2 = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)

        self.apply(self._init_weights)

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if isinstance(module, nn.Linear) and module.bias is not None:
                nn.init.zeros_(module.bias)

    def _causal_mask(self, seq_len: int, device: torch.device) -> torch.Tensor:
        mask = torch.full((seq_len, seq_len), float("-inf"), device=device)
        mask = torch.triu(mask, diagonal=1)
        return mask

    def forward(self, tok1: torch.Tensor, tok2: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # tok1, tok2: (B, T)
        bsz, seq_len = tok1.shape
        if seq_len > self.cfg.max_seq_len:
            raise ValueError(
                f"Sequence length {seq_len} exceeds max_seq_len {self.cfg.max_seq_len}"
            )

        pos = torch.arange(0, seq_len, device=tok1.device).unsqueeze(0)
        x = self.tok1_emb(tok1) + self.tok2_emb(tok2) + self.pos_emb(pos)
        x = self.drop(x)

        mask = self._causal_mask(seq_len, tok1.device)
        x = self.encoder(x, mask=mask)
        x = self.ln_f(x)

        logits1 = self.head1(x)
        logits2 = self.head2(x)
        return logits1, logits2
