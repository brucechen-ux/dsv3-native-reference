import importlib.util

import pytest
import torch

from dsv4_native import DSV4ForCausalLM, set_seed
from dsv4_native.data import make_random_batch
from dsv4_native.numpy_gradcheck import dense_micro_config


pytestmark = pytest.mark.skipif(
    importlib.util.find_spec("transformers") is None,
    reason="transformers is not installed",
)


def test_hf_deepseek_v4_dense_micro_alignment():
    if importlib.util.find_spec("transformers.models.deepseek_v4") is None:
        pytest.skip("installed transformers does not provide deepseek_v4")

    from transformers.models.deepseek_v4.configuration_deepseek_v4 import (
        DeepseekV4Config as HFDeepseekV4Config,
    )
    from transformers.models.deepseek_v4.modeling_deepseek_v4 import (
        DeepseekV4ForCausalLM as HFDeepseekV4ForCausalLM,
    )

    set_seed(2026, deterministic=True)
    cfg = dense_micro_config()
    hf_cfg = HFDeepseekV4Config(**{k: v for k, v in cfg.to_dict().items() if k != "model_type"})
    hf_cfg.attention_dropout = 0.0
    hf_cfg.use_cache = False
    setattr(hf_cfg, "_attn_implementation", "eager")
    setattr(hf_cfg, "attn_implementation", "eager")

    native_model = DSV4ForCausalLM(cfg).cpu().float()
    hf_model = HFDeepseekV4ForCausalLM(hf_cfg).cpu().float()
    missing, unexpected = hf_model.load_state_dict(native_model.state_dict(), strict=False)
    assert not missing
    assert not unexpected

    batch = make_random_batch(1, 3, cfg.vocab_size, device=torch.device("cpu"), seed=31)
    native_model.eval()
    hf_model.eval()
    with torch.no_grad():
        native_out = native_model(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
            labels=batch["labels"],
            output_hidden_states=True,
            use_cache=False,
        )
        hf_out = hf_model(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
            labels=batch["labels"],
            output_hidden_states=True,
            use_cache=False,
            return_dict=True,
        )

    torch.testing.assert_close(native_out["logits"], hf_out.logits, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(native_out["loss"], hf_out.loss, atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(native_out["hidden_states"][-1], hf_out.hidden_states[-1], atol=1e-5, rtol=1e-5)
