import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dsv3_native import DSV3ForCausalLM, build_adamw, load_checkpoint, save_checkpoint, set_seed, tiny_dsv3_config
from dsv3_native.compare import compare_state_dicts, print_diff_report
from dsv3_native.data import make_random_batch
from dsv3_native.training import train_step


def main():
    set_seed(2026)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = tiny_dsv3_config()

    model = DSV3ForCausalLM(cfg).to(device)
    optimizer = build_adamw(model, lr=1e-3, weight_decay=0.0)
    batch = make_random_batch(2, 16, cfg.vocab_size, device=device, seed=17)
    train_step(model, batch, optimizer)

    ckpt_path = ROOT / "outputs" / "checkpoint_roundtrip.pt"
    save_checkpoint(
        ckpt_path,
        model,
        optimizer,
        step=1,
        extra={"purpose": "roundtrip", "config": cfg.to_dict()},
    )

    restored_model = DSV3ForCausalLM(cfg).to(device)
    restored_optimizer = build_adamw(restored_model, lr=1e-3, weight_decay=0.0)
    meta = load_checkpoint(ckpt_path, restored_model, restored_optimizer, map_location=device, strict=True)

    report = compare_state_dicts(model.state_dict(), restored_model.state_dict(), atol=0.0, rtol=0.0)
    print(f"checkpoint={ckpt_path}")
    print(f"loaded_step={meta['step']} extra={meta['extra']}")
    print(f"state_dict_allclose={report.allclose}")
    print_diff_report(report, limit=10)

    if meta["step"] != 1:
        raise AssertionError(f"expected step 1, got {meta['step']}")
    if not report.allclose:
        raise AssertionError("checkpoint roundtrip changed model state")


if __name__ == "__main__":
    main()
