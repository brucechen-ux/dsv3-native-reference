import torch

from dsv4_native import (
    DSV4ForCausalLM,
    DeepseekV4Config,
    build_adamw,
    load_checkpoint,
    save_checkpoint,
    set_seed,
    tiny_dsv4_config,
    train_step,
)
from dsv4_native.compare import ActivationRecorder, compare_state_dicts, compare_tensors
from dsv4_native.data import make_random_batch


def test_tiny_config_is_deepseek_v4_config():
    cfg = tiny_dsv4_config()
    assert isinstance(cfg, DeepseekV4Config)
    assert cfg.num_key_value_heads == 1
    assert cfg.qk_rope_head_dim == int(cfg.head_dim * cfg.partial_rotary_factor)
    assert cfg.layer_types == [
        "sliding_attention",
        "heavily_compressed_attention",
        "compressed_sparse_attention",
    ]
    assert cfg.num_local_experts == cfg.n_routed_experts


def test_forward_backward_train_step():
    set_seed(2026)
    cfg = tiny_dsv4_config()
    model = DSV4ForCausalLM(cfg)
    optimizer = build_adamw(model, lr=1e-3, weight_decay=0.0)
    batch = make_random_batch(2, 16, cfg.vocab_size, device=torch.device("cpu"), seed=7)

    out = model(input_ids=batch["input_ids"], labels=batch["labels"], use_cache=False)
    assert out["loss"] is not None
    assert out["logits"].shape == (2, 16, cfg.vocab_size)
    assert out["last_hidden_state"].shape == (2, 16, cfg.hidden_size)
    assert out["past_key_values"] is None

    result = train_step(model, batch, optimizer)
    assert torch.isfinite(result["loss"])
    assert result["grad_norm_before_clip"].item() > 0


def test_compare_helpers_and_activation_recorder():
    set_seed(2026)
    cfg = tiny_dsv4_config()
    model_a = DSV4ForCausalLM(cfg)
    model_b = DSV4ForCausalLM(cfg)
    model_b.load_state_dict(model_a.state_dict())

    batch = make_random_batch(2, 8, cfg.vocab_size, device=torch.device("cpu"), seed=9)
    model_a.eval()
    model_b.eval()

    with torch.no_grad(), ActivationRecorder(model_a, patterns=["model.layers.0.self_attn"], detach_cpu=True) as rec:
        out_a = model_a(input_ids=batch["input_ids"], labels=batch["labels"])
        out_b = model_b(input_ids=batch["input_ids"], labels=batch["labels"])

    logits_diff = compare_tensors(out_a["logits"], out_b["logits"], name="logits", atol=0.0, rtol=0.0)
    state_report = compare_state_dicts(model_a.state_dict(), model_b.state_dict(), atol=0.0, rtol=0.0)

    assert logits_diff.allclose
    assert state_report.allclose
    assert any("model.layers.0.self_attn" in name for name in rec.activations)


def test_checkpoint_roundtrip(tmp_path):
    set_seed(2026)
    cfg = tiny_dsv4_config()
    model = DSV4ForCausalLM(cfg)
    optimizer = build_adamw(model, lr=1e-3, weight_decay=0.0)
    batch = make_random_batch(2, 8, cfg.vocab_size, device=torch.device("cpu"), seed=13)
    train_step(model, batch, optimizer)

    ckpt_path = tmp_path / "roundtrip.pt"
    save_checkpoint(ckpt_path, model, optimizer, step=3, extra={"tag": "unit"})

    restored_model = DSV4ForCausalLM(cfg)
    restored_optimizer = build_adamw(restored_model, lr=1e-3, weight_decay=0.0)
    meta = load_checkpoint(ckpt_path, restored_model, restored_optimizer, map_location="cpu", strict=True)
    report = compare_state_dicts(model.state_dict(), restored_model.state_dict(), atol=0.0, rtol=0.0)

    assert meta["step"] == 3
    assert meta["extra"]["tag"] == "unit"
    assert report.allclose
