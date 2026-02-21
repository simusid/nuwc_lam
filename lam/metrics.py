from typing import Dict, Tuple

import torch


def topk_accuracy(logits: torch.Tensor, targets: torch.Tensor, topk: Tuple[int, ...] = (1, 5)) -> Dict[str, float]:
    # logits: (B, T, V), targets: (B, T)
    bsz, seq_len, vocab = logits.shape
    with torch.no_grad():
        logits = logits.view(-1, vocab)
        targets = targets.view(-1)
        maxk = max(topk)
        _, pred = logits.topk(maxk, dim=1)
        pred = pred.t()
        correct = pred.eq(targets.unsqueeze(0))
        out = {}
        for k in topk:
            correct_k = correct[:k].reshape(-1).float().sum().item()
            out[f"acc@{k}"] = correct_k / targets.numel()
        return out
