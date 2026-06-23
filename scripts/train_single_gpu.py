import argparse
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dsv3_native import DSV3ForCausalLM, build_adamw, load_checkpoint, save_checkpoint, set_seed, tiny_dsv3_config
from dsv3_native.data import make_deterministic_batch
from dsv3_native.training import grad_global_norm


def parse_args():
    parser = argparse.ArgumentParser(description="Single-card native PyTorch DSV3 reference training")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--deterministic", action="store_true")
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--seq-len", type=int, default=16)
    parser.add_argument("--grad-accum-steps", type=int, default=1)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--grad-clip", type=float, default=None)
    parser.add_argument("--log-interval", type=int, default=1)
    parser.add_argument("--save-interval", type=int, default=0)
    parser.add_argument("--out-dir", type=str, default="outputs/native_train")
    parser.add_argument("--resume", type=str, default=None)
    return parser.parse_args()


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda was requested but CUDA is not available")
    return torch.device(name)


def main():
    args = parse_args()
    if args.steps < 0:
        raise ValueError("--steps must be non-negative")
    if args.grad_accum_steps <= 0:
        raise ValueError("--grad-accum-steps must be positive")
    if args.log_interval <= 0:
        raise ValueError("--log-interval must be positive")

    set_seed(args.seed, deterministic=args.deterministic)
    device = resolve_device(args.device)

    cfg = tiny_dsv3_config()
    model = DSV3ForCausalLM(cfg).to(device)
    optimizer = build_adamw(model, lr=args.lr, weight_decay=args.weight_decay)

    start_step = 0
    if args.resume:
        meta = load_checkpoint(args.resume, model, optimizer, map_location=device, strict=True)
        start_step = meta["step"]
        print(f"resumed path={args.resume} step={start_step} extra={meta['extra']}")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"device={device} steps={args.steps} start_step={start_step} "
        f"batch_size={args.batch_size} seq_len={args.seq_len} grad_accum_steps={args.grad_accum_steps}"
    )

    start_time = time.perf_counter()
    interval_time = start_time
    interval_tokens = 0

    for step in range(start_step, args.steps):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        loss_accum = 0.0

        for micro_idx in range(args.grad_accum_steps):
            batch = make_deterministic_batch(
                batch_size=args.batch_size,
                seq_len=args.seq_len,
                vocab_size=cfg.vocab_size,
                device=device,
                base_seed=args.seed,
                step=step,
                micro_idx=micro_idx,
                grad_accum_steps=args.grad_accum_steps,
            )
            outputs = model(
                input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"],
                labels=batch["labels"],
            )
            loss = outputs["loss"]
            if loss is None:
                raise RuntimeError("model did not return a loss")
            (loss / args.grad_accum_steps).backward()
            loss_accum += float(loss.detach().item())

        grad_norm_before = grad_global_norm(model).detach()
        if args.grad_clip is not None:
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        grad_norm_after = grad_global_norm(model).detach()
        optimizer.step()

        completed_step = step + 1
        interval_tokens += args.batch_size * args.seq_len * args.grad_accum_steps

        if completed_step % args.log_interval == 0 or completed_step == args.steps:
            now = time.perf_counter()
            interval_elapsed = max(now - interval_time, 1e-12)
            elapsed = now - start_time
            tokens_s = interval_tokens / interval_elapsed
            lr = optimizer.param_groups[0]["lr"]
            print(
                f"step={completed_step} "
                f"loss={loss_accum / args.grad_accum_steps:.6f} "
                f"grad_norm_before_clip={grad_norm_before.item():.6f} "
                f"grad_norm_after_clip={grad_norm_after.item():.6f} "
                f"tokens/s={tokens_s:.2f} elapsed={elapsed:.2f}s lr={lr:.6e}"
            )
            interval_time = now
            interval_tokens = 0

        if args.save_interval and completed_step % args.save_interval == 0:
            ckpt_path = out_dir / f"checkpoint_step_{completed_step}.pt"
            save_checkpoint(
                ckpt_path,
                model,
                optimizer,
                step=completed_step,
                extra={"seed": args.seed, "config": cfg.to_dict()},
            )
            print(f"saved checkpoint={ckpt_path}")


if __name__ == "__main__":
    main()
