import argparse
import os
import time
from typing import Dict

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from torch.utils.tensorboard import SummaryWriter

from lam.data import TokenPairDataset, load_token_pairs_from_path
from lam.metrics import topk_accuracy
from lam.model import DualCodebookTransformer, ModelConfig


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train a dual-codebook causal transformer")
    p.add_argument("--data", required=True, help="Path to .pt file containing tok1/tok2")
    p.add_argument("--seq-len", type=int, default=1024)
    p.add_argument("--max-seq-len", type=int, default=2048)
    p.add_argument("--vocab-size", type=int, default=2048)
    p.add_argument("--d-model", type=int, default=512)
    p.add_argument("--n-heads", type=int, default=8)
    p.add_argument("--n-layers", type=int, default=8)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--val-split", type=float, default=0.05)
    p.add_argument("--log-every", type=int, default=50)
    p.add_argument("--save-dir", default="checkpoints")
    p.add_argument("--log-dir", default="runs")
    p.add_argument("--device", default=None, help="cuda, mps, or cpu")
    p.add_argument("--seed", type=int, default=1337)
    p.add_argument("--resume", default=None, help="Path to checkpoint to resume")
    return p.parse_args()


def set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def save_checkpoint(path: str, model: torch.nn.Module, optim: torch.optim.Optimizer, epoch: int, args: argparse.Namespace, val_loss: float) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": optim.state_dict(),
            "epoch": epoch,
            "args": vars(args),
            "val_loss": val_loss,
        },
        path,
    )


def load_checkpoint(path: str, model: torch.nn.Module, optim: torch.optim.Optimizer) -> int:
    ckpt = torch.load(path, map_location="cpu")
    model.load_state_dict(ckpt["model"])
    optim.load_state_dict(ckpt["optimizer"])
    return ckpt.get("epoch", 0)


def step(model: torch.nn.Module, batch, device: torch.device) -> Dict[str, float]:
    x1, x2, y1, y2 = [t.to(device) for t in batch]
    logits1, logits2 = model(x1, x2)
    loss1 = F.cross_entropy(logits1.view(-1, logits1.size(-1)), y1.view(-1))
    loss2 = F.cross_entropy(logits2.view(-1, logits2.size(-1)), y2.view(-1))
    loss = loss1 + loss2
    acc1 = topk_accuracy(logits1, y1)
    acc2 = topk_accuracy(logits2, y2)
    out = {
        "loss": loss.item(),
        "loss1": loss1.item(),
        "loss2": loss2.item(),
        "acc1@1": acc1["acc@1"],
        "acc1@5": acc1["acc@5"],
        "acc2@1": acc2["acc@1"],
        "acc2@5": acc2["acc@5"],
    }
    return loss, out


def evaluate(model: torch.nn.Module, loader: DataLoader, device: torch.device) -> Dict[str, float]:
    model.eval()
    totals = {"loss": 0.0, "loss1": 0.0, "loss2": 0.0, "acc1@1": 0.0, "acc1@5": 0.0, "acc2@1": 0.0, "acc2@5": 0.0}
    count = 0
    with torch.no_grad():
        for batch in loader:
            loss, out = step(model, batch, device)
            for k in totals:
                totals[k] += out[k]
            count += 1
    if count == 0:
        return totals
    return {k: v / count for k, v in totals.items()}


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    device = args.device
    if device is None:
        if torch.cuda.is_available():
            device = "cuda"
        elif torch.backends.mps.is_available():
            device = "mps"
        else:
            device = "cpu"
    device = torch.device(device)

    tok1, tok2 = load_token_pairs_from_path(args.data)
    dataset = TokenPairDataset(tok1, tok2, args.seq_len)

    val_size = int(len(dataset) * args.val_split)
    train_size = len(dataset) - val_size
    indices = list(range(len(dataset)))
    train_ds = Subset(dataset, indices[:train_size])
    val_ds = Subset(dataset, indices[train_size:]) if val_size > 0 else None

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size) if val_ds else None

    cfg = ModelConfig(
        vocab_size=args.vocab_size,
        d_model=args.d_model,
        n_heads=args.n_heads,
        n_layers=args.n_layers,
        dropout=args.dropout,
        max_seq_len=args.max_seq_len,
    )
    model = DualCodebookTransformer(cfg).to(device)

    optim = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    writer = SummaryWriter(log_dir=args.log_dir)
    writer.add_text("config", str(vars(args)))

    start_epoch = 0
    if args.resume:
        start_epoch = load_checkpoint(args.resume, model, optim)

    best_val = float("inf")
    os.makedirs(args.save_dir, exist_ok=True)

    for epoch in range(start_epoch, args.epochs):
        model.train()
        t0 = time.time()
        for step_idx, batch in enumerate(train_loader, start=1):
            optim.zero_grad(set_to_none=True)
            loss, out = step(model, batch, device)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optim.step()

            if step_idx % args.log_every == 0:
                elapsed = time.time() - t0
                print(
                    f"epoch={epoch+1} step={step_idx} loss={out['loss']:.4f} "
                    f"acc1@1={out['acc1@1']:.4f} acc2@1={out['acc2@1']:.4f} "
                    f"time={elapsed:.1f}s"
                )
                global_step = epoch * len(train_loader) + step_idx
                writer.add_scalar("train/loss", out["loss"], global_step)
                writer.add_scalar("train/loss1", out["loss1"], global_step)
                writer.add_scalar("train/loss2", out["loss2"], global_step)
                writer.add_scalar("train/acc1@1", out["acc1@1"], global_step)
                writer.add_scalar("train/acc1@5", out["acc1@5"], global_step)
                writer.add_scalar("train/acc2@1", out["acc2@1"], global_step)
                writer.add_scalar("train/acc2@5", out["acc2@5"], global_step)
                t0 = time.time()

        val_metrics = None
        if val_loader is not None:
            val_metrics = evaluate(model, val_loader, device)
            print(
                "val "
                + " ".join([f"{k}={v:.4f}" for k, v in val_metrics.items()])
            )
            writer.add_scalar("val/loss", val_metrics["loss"], epoch + 1)
            writer.add_scalar("val/loss1", val_metrics["loss1"], epoch + 1)
            writer.add_scalar("val/loss2", val_metrics["loss2"], epoch + 1)
            writer.add_scalar("val/acc1@1", val_metrics["acc1@1"], epoch + 1)
            writer.add_scalar("val/acc1@5", val_metrics["acc1@5"], epoch + 1)
            writer.add_scalar("val/acc2@1", val_metrics["acc2@1"], epoch + 1)
            writer.add_scalar("val/acc2@5", val_metrics["acc2@5"], epoch + 1)

        save_checkpoint(os.path.join(args.save_dir, "last.pt"), model, optim, epoch + 1, args, val_metrics["loss"] if val_metrics else float("inf"))
        if val_metrics and val_metrics["loss"] < best_val:
            best_val = val_metrics["loss"]
            save_checkpoint(os.path.join(args.save_dir, "best.pt"), model, optim, epoch + 1, args, best_val)

    print("done")
    writer.close()


if __name__ == "__main__":
    main()
