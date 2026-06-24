"""Megatron / Megatron-Core alignment notes.

This module intentionally does not import Megatron. It documents the comparison
boundary and keeps small naming hints for future conversion scripts.

Recommended alignment order:

1. Disable TP/PP/DP and first align single-card behavior.
2. Use FP32 first; only move to bf16/fp16 after FP32 passes.
3. Disable dropout.
4. Fix seed, input_ids, labels, and attention_mask.
5. Compare logits.
6. Compare loss.
7. Compare every layer's hidden_states.
8. Compare attention output, MLP output, and MoE output.
9. Compare gradients.
10. Compare parameter changes after optimizer.step().
11. If Megatron uses tensor-parallel shards, gather full tensors before comparing
    them to this native reference.

Additional caveats:

- Disable activation checkpointing/recompute for early alignment.
- If Megatron uses vocab-parallel cross entropy, compare gathered logits with
  standard CE or verify the exact same loss reduction and ignore_index.
- Keep RoPE theta, RoPE interleave, MLA ranks, MoE counts, grouped routing
  settings, and initialization seed identical.
"""


def native_key_to_megatron_hint(native_key: str) -> str:
    """Return a rough hint for mapping native parameter keys to Megatron-style names.

    This is only a placeholder because actual Megatron key names depend on the implementation.
    """
    replacements = [
        ("model.embed_tokens.weight", "embedding.word_embeddings.weight"),
        ("model.layers.", "decoder.layers."),
        ("input_layernorm.weight", "input_layernorm.weight"),
        ("post_attention_layernorm.weight", "pre_mlp_layernorm.weight"),
        ("self_attn.o_proj.weight", "self_attention.linear_proj.weight"),
        ("mlp.gate_proj.weight", "mlp.linear_fc1_gate.weight"),
        ("mlp.up_proj.weight", "mlp.linear_fc1_up.weight"),
        ("mlp.down_proj.weight", "mlp.linear_fc2.weight"),
        ("lm_head.weight", "output_layer.weight"),
    ]
    out = native_key
    for src, dst in replacements:
        out = out.replace(src, dst)
    return out
