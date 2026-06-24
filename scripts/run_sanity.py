import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dsv4_native import DSV4ForCausalLM, tiny_dsv4_config, build_adamw, train_step, set_seed
from dsv4_native.data import make_random_batch


def main():
    set_seed(2026)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    cfg = tiny_dsv4_config()
    model = DSV4ForCausalLM(cfg).to(device)
    optimizer = build_adamw(model, lr=1e-3, weight_decay=0.0)

    batch = make_random_batch(batch_size=2, seq_len=16, vocab_size=cfg.vocab_size, device=device, seed=7)

    model.eval()
    with torch.no_grad():
        before = model(input_ids=batch["input_ids"], labels=batch["labels"], use_cache=False)

    result = train_step(model, batch, optimizer)

    model.eval()
    with torch.no_grad():
        after = model(input_ids=batch["input_ids"], labels=batch["labels"], use_cache=False)

    print(f"device={device}")
    print(f"loss_before={before['loss'].item():.6f}")
    print(f"loss_train_step={result['loss'].item():.6f}")
    print(f"loss_after={after['loss'].item():.6f}")
    print(f"grad_norm_before_clip={result['grad_norm_before_clip'].item():.6f}")
    print(f"grad_norm_after_clip={result['grad_norm_after_clip'].item():.6f}")
    print(f"logits_shape={tuple(result['logits'].shape)}")
    print(f"cache_layers={len(after['past_key_values']) if after['past_key_values'] is not None else 0}")


if __name__ == "__main__":
    main()
