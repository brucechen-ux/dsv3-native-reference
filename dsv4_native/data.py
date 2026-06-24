from typing import Dict

import torch
from torch.utils.data import Dataset


class RandomTokenDataset(Dataset):
    """Toy token dataset for framework sanity checks.

    Do not use this for real training. It is only for testing forward/backward/optimizer wiring.
    """

    def __init__(self, num_samples: int, seq_len: int, vocab_size: int, seed: int = 1234):
        super().__init__()
        gen = torch.Generator()
        gen.manual_seed(seed)
        self.input_ids = torch.randint(
            low=3,
            high=vocab_size,
            size=(num_samples, seq_len),
            generator=gen,
            dtype=torch.long,
        )

    def __len__(self) -> int:
        return self.input_ids.shape[0]

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        x = self.input_ids[idx].clone()
        return {
            "input_ids": x,
            "labels": x.clone(),
            "attention_mask": torch.ones_like(x),
        }


def make_random_batch(batch_size: int, seq_len: int, vocab_size: int, device: torch.device, seed: int = 1234):
    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed)
    input_ids = torch.randint(3, vocab_size, (batch_size, seq_len), generator=gen, dtype=torch.long).to(device)
    return {
        "input_ids": input_ids,
        "labels": input_ids.clone(),
        "attention_mask": torch.ones_like(input_ids, device=device),
    }


def make_deterministic_batch(
    batch_size: int,
    seq_len: int,
    vocab_size: int,
    device: torch.device,
    base_seed: int,
    step: int,
    micro_idx: int = 0,
    grad_accum_steps: int = 1,
):
    seed = base_seed + step * grad_accum_steps + micro_idx
    return make_random_batch(
        batch_size=batch_size,
        seq_len=seq_len,
        vocab_size=vocab_size,
        device=device,
        seed=seed,
    )
