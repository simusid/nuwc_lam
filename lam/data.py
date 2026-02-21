import os
from typing import List, Tuple

import torch
from torch.utils.data import Dataset


def _flatten_tokens(t: torch.Tensor) -> torch.Tensor:
    if t.dim() == 2 and t.shape[1] == 1:
        t = t[:, 0]
    return t.contiguous().view(-1)


class TokenPairDataset(Dataset):
    def __init__(self, tok1: torch.Tensor, tok2: torch.Tensor, seq_len: int) -> None:
        tok1 = _flatten_tokens(tok1)
        tok2 = _flatten_tokens(tok2)
        if tok1.shape[0] != tok2.shape[0]:
            raise ValueError("tok1 and tok2 must have the same length")
        if tok1.shape[0] <= seq_len:
            raise ValueError("Sequence length must be smaller than token length")

        self.tok1 = tok1.long()
        self.tok2 = tok2.long()
        self.seq_len = seq_len
        self.length = tok1.shape[0] - seq_len

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        i = idx
        j = idx + self.seq_len
        x1 = self.tok1[i:j]
        x2 = self.tok2[i:j]
        y1 = self.tok1[i + 1 : j + 1]
        y2 = self.tok2[i + 1 : j + 1]
        return x1, x2, y1, y2


def load_token_pairs(path: str) -> Tuple[torch.Tensor, torch.Tensor]:
    obj = torch.load(path, map_location="cpu")
    if isinstance(obj, dict):
        if "tok1" in obj and "tok2" in obj:
            tok1 = obj["tok1"]
            tok2 = obj["tok2"]
        elif "tokens_1" in obj and "tokens_2" in obj:
            tok1 = obj["tokens_1"]
            tok2 = obj["tokens_2"]
        else:
            raise KeyError("Expected keys 'tok1'/'tok2' or 'tokens_1'/'tokens_2' in token file")
    elif isinstance(obj, (tuple, list)) and len(obj) == 2:
        tok1, tok2 = obj
    else:
        raise TypeError("Token file must be dict with tok1/tok2 or a (tok1, tok2) tuple")
    return tok1, tok2


def _load_many(paths: List[str]) -> Tuple[torch.Tensor, torch.Tensor]:
    tok1_list = []
    tok2_list = []
    for p in paths:
        t1, t2 = load_token_pairs(p)
        tok1_list.append(_flatten_tokens(t1))
        tok2_list.append(_flatten_tokens(t2))
    tok1 = torch.cat(tok1_list, dim=0)
    tok2 = torch.cat(tok2_list, dim=0)
    return tok1, tok2


def load_token_pairs_from_path(path: str) -> Tuple[torch.Tensor, torch.Tensor]:
    if os.path.isdir(path):
        files = [
            os.path.join(path, f)
            for f in os.listdir(path)
            if f.endswith(".pt")
        ]
        files.sort()
        if not files:
            raise FileNotFoundError(f"No .pt files found in directory: {path}")
        return _load_many(files)
    return load_token_pairs(path)
