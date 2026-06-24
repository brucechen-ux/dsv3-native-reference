import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dsv4_native import DSV4ForCausalLM, tiny_dsv4_config, set_seed
from dsv4_native.data import make_random_batch
from dsv4_native.compare import compare_tensors, compare_state_dicts, print_diff_report


def main():
    set_seed(2026)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = tiny_dsv4_config()

    model_a = DSV4ForCausalLM(cfg).to(device)
    model_b = DSV4ForCausalLM(cfg).to(device)
    model_b.load_state_dict(model_a.state_dict())

    batch = make_random_batch(2, 16, cfg.vocab_size, device=device, seed=11)

    model_a.eval()
    model_b.eval()
    with torch.no_grad():
        out_a = model_a(input_ids=batch["input_ids"], labels=batch["labels"], output_hidden_states=True)
        out_b = model_b(input_ids=batch["input_ids"], labels=batch["labels"], output_hidden_states=True)

    print(compare_tensors(out_a["logits"], out_b["logits"], name="logits"))
    print(compare_tensors(out_a["loss"], out_b["loss"], name="loss"))
    print(compare_tensors(out_a["hidden_states"][-1], out_b["hidden_states"][-1], name="final_hidden_state"))

    state_report = compare_state_dicts(model_a.state_dict(), model_b.state_dict())
    print(f"state_dict_allclose={state_report.allclose}")
    if state_report.worst_diff is not None:
        print(f"state_dict_worst={state_report.worst_diff}")
    print_diff_report(state_report, limit=10)

    if not state_report.allclose:
        raise AssertionError("state_dicts differ")


if __name__ == "__main__":
    main()
