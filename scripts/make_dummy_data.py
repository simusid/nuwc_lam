import argparse
import os

import torch


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Create dummy tok1/tok2 tensors")
    p.add_argument("--out", required=True, help="Output .pt path")
    p.add_argument("--length", type=int, default=50000)
    p.add_argument("--vocab-size", type=int, default=2048)
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    g = torch.Generator().manual_seed(args.seed)
    tok1 = torch.randint(0, args.vocab_size, (args.length, 1), generator=g)
    tok2 = torch.randint(0, args.vocab_size, (args.length, 1), generator=g)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    torch.save({"tok1": tok1, "tok2": tok2}, args.out)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
