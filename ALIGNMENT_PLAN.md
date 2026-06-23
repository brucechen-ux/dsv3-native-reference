# DSV3 Native Reference Alignment Plan

Use this order when comparing the native PyTorch reference with Megatron /
Megatron-Core or another training framework.

1. Disable tensor parallel, pipeline parallel, data parallel, expert parallel,
   and sequence parallel. Start with single-card behavior.
2. Run FP32 first. Consider bf16/fp16 only after FP32 alignment passes.
3. Disable dropout and activation recompute/checkpointing.
4. Fix seed, `input_ids`, `labels`, `attention_mask`, and `position_ids` if used.
5. Compare logits.
6. Compare causal LM loss.
7. Compare every decoder layer's hidden states.
8. Compare attention output, dense MLP output, and MoE output.
9. Compare gradients parameter by parameter.
10. Compare parameter deltas after `optimizer.step()`.
11. If the other framework uses tensor-parallel shards, gather each sharded
    tensor into the full tensor before comparing with this reference.

Keep these settings identical across both sides:

- `DeepseekV3Config` fields
- RoPE theta and `rope_interleave`
- MLA ranks and dimensions
- MoE expert counts, group counts, top-k settings, normalization, and scaling
- initialization seed
- optimizer hyperparameters
- loss reduction and `ignore_index`
