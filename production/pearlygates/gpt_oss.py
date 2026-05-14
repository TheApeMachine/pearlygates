"""Custom TransformerLens loader for OpenAI GPT-OSS-20B.

TransformerLens may not expose GPT-OSS through ``HookedTransformer.from_pretrained``
in every installed version. This loader mirrors the public demo path: it builds a
HookedTransformer with a MoE config, streams tensors from safetensors shards, and
dequantizes MXFP4 expert tensors layer by layer to keep peak memory manageable.
"""

from __future__ import annotations

import gc
import json
from pathlib import Path
from typing import Any

import einops
import torch
from safetensors import safe_open
from transformers import AutoTokenizer
from transformers.integrations.mxfp4 import convert_moe_packed_tensors

GPT_OSS_20B = "openai/gpt-oss-20b"


def load_gpt_oss_20b(
    *,
    device: str,
    dtype: torch.dtype,
    n_layers: int | None = None,
    n_ctx: int | None = None,
    trust_remote_code: bool = True,
):
    """Load GPT-OSS-20B into TransformerLens from local/HF safetensors."""

    from huggingface_hub import snapshot_download
    from transformer_lens import HookedTransformer, HookedTransformerConfig

    model_path = _model_path(snapshot_download)
    index = json.loads((model_path / "model.safetensors.index.json").read_text(encoding="utf-8"))
    weight_map = index["weight_map"]

    layer_count = int(n_layers or 24)
    cfg = HookedTransformerConfig(
        n_layers=layer_count,
        d_model=2880,
        d_head=64,
        n_heads=64,
        d_mlp=2880,
        n_ctx=int(n_ctx or 4096),
        d_vocab=201088,
        act_fn="silu",
        normalization_type="RMS",
        positional_embedding_type="rotary",
        rotary_base=150000,
        eps=1e-5,
        n_key_value_heads=8,
        gated_mlp=True,
        use_local_attn=False,
        rotary_dim=64,
        num_experts=32,
        experts_per_token=4,
        dtype=dtype,
        device="cpu",
        original_architecture="GptOssForCausalLM",
        model_name=GPT_OSS_20B,
    )
    tokenizer = AutoTokenizer.from_pretrained(str(model_path), trust_remote_code=trust_remote_code)
    model = HookedTransformer(cfg, tokenizer, move_to_device=False)
    expected = set(model.state_dict())

    _load_if_expected(
        model,
        expected,
        "embed.W_E",
        _tensor("model.embed_tokens.weight", weight_map, model_path),
        dtype,
    )
    gc.collect()

    for layer in range(layer_count):
        layer_state = _layer_state(layer, cfg, weight_map, model_path, dtype, expected)
        for key, value in layer_state.items():
            _load_if_expected(model, expected, key, value, dtype)
        del layer_state
        gc.collect()

    _load_if_expected(
        model,
        expected,
        "ln_final.w",
        _tensor("model.norm.weight", weight_map, model_path),
        dtype,
    )
    _load_if_expected(
        model,
        expected,
        "unembed.W_U",
        _tensor("lm_head.weight", weight_map, model_path).T,
        dtype,
    )
    _load_if_expected(
        model,
        expected,
        "unembed.b_U",
        torch.zeros(cfg.d_vocab, dtype=dtype),
        dtype,
    )
    gc.collect()

    if device != "cpu":
        model.to(device)
        model.cfg.device = device
    for param in model.parameters():
        param.requires_grad = False
    return model


def _model_path(snapshot_download: Any) -> Path:
    cache_path = Path.home() / ".cache/huggingface/hub/models--openai--gpt-oss-20b"
    snapshots = cache_path / "snapshots"
    if snapshots.exists():
        snapshot_dirs = sorted(path for path in snapshots.iterdir() if path.is_dir())
        if snapshot_dirs:
            return snapshot_dirs[-1]
    return Path(snapshot_download(GPT_OSS_20B))


def _tensor(name: str, weight_map: dict[str, str], model_path: Path) -> torch.Tensor:
    shard = weight_map[name]
    with safe_open(model_path / shard, framework="pt", device="cpu") as handle:
        return handle.get_tensor(name)


def _load_if_expected(
    model: Any,
    expected: set[str],
    key: str,
    value: torch.Tensor,
    dtype: torch.dtype,
) -> None:
    if key not in expected:
        return
    model.load_state_dict({key: value.to(dtype=dtype).contiguous()}, strict=False)


def _layer_state(
    layer: int,
    cfg: Any,
    weight_map: dict[str, str],
    model_path: Path,
    dtype: torch.dtype,
    expected: set[str],
) -> dict[str, torch.Tensor]:
    state: dict[str, torch.Tensor] = {}
    prefix = f"model.layers.{layer}"

    def gt(name: str) -> torch.Tensor:
        return _tensor(name, weight_map, model_path)

    state[f"blocks.{layer}.ln1.w"] = gt(f"{prefix}.input_layernorm.weight")
    state[f"blocks.{layer}.ln2.w"] = gt(f"{prefix}.post_attention_layernorm.weight")

    q_w = gt(f"{prefix}.self_attn.q_proj.weight")
    k_w = gt(f"{prefix}.self_attn.k_proj.weight")
    v_w = gt(f"{prefix}.self_attn.v_proj.weight")
    o_w = gt(f"{prefix}.self_attn.o_proj.weight")
    state[f"blocks.{layer}.attn.W_Q"] = einops.rearrange(q_w, "(n h) m -> n m h", n=cfg.n_heads)
    state[f"blocks.{layer}.attn._W_K"] = einops.rearrange(
        k_w, "(n h) m -> n m h", n=cfg.n_key_value_heads
    )
    state[f"blocks.{layer}.attn._W_V"] = einops.rearrange(
        v_w, "(n h) m -> n m h", n=cfg.n_key_value_heads
    )
    state[f"blocks.{layer}.attn.W_O"] = einops.rearrange(o_w, "m (n h) -> n h m", n=cfg.n_heads)
    del q_w, k_w, v_w, o_w

    state[f"blocks.{layer}.attn.b_Q"] = _maybe_bias(
        f"{prefix}.self_attn.q_proj.bias",
        weight_map,
        lambda x: einops.rearrange(x, "(n h) -> n h", n=cfg.n_heads),
        (cfg.n_heads, cfg.d_head),
        dtype,
        model_path,
    )
    state[f"blocks.{layer}.attn._b_K"] = _maybe_bias(
        f"{prefix}.self_attn.k_proj.bias",
        weight_map,
        lambda x: einops.rearrange(x, "(n h) -> n h", n=cfg.n_key_value_heads),
        (cfg.n_key_value_heads, cfg.d_head),
        dtype,
        model_path,
    )
    state[f"blocks.{layer}.attn._b_V"] = _maybe_bias(
        f"{prefix}.self_attn.v_proj.bias",
        weight_map,
        lambda x: einops.rearrange(x, "(n h) -> n h", n=cfg.n_key_value_heads),
        (cfg.n_key_value_heads, cfg.d_head),
        dtype,
        model_path,
    )
    state[f"blocks.{layer}.attn.b_O"] = _maybe_bias(
        f"{prefix}.self_attn.o_proj.bias",
        weight_map,
        lambda x: x,
        (cfg.d_model,),
        dtype,
        model_path,
    )

    if f"blocks.{layer}.mlp.W_gate.weight" in expected:
        state[f"blocks.{layer}.mlp.W_gate.weight"] = gt(f"{prefix}.mlp.router.weight")
    if f"blocks.{layer}.mlp.W_gate.bias" in expected:
        state[f"blocks.{layer}.mlp.W_gate.bias"] = gt(f"{prefix}.mlp.router.bias")

    gate_up = convert_moe_packed_tensors(
        gt(f"{prefix}.mlp.experts.gate_up_proj_blocks"),
        gt(f"{prefix}.mlp.experts.gate_up_proj_scales"),
    ).to(dtype=dtype)
    gate_up_bias = gt(f"{prefix}.mlp.experts.gate_up_proj_bias").to(dtype=dtype)
    down = convert_moe_packed_tensors(
        gt(f"{prefix}.mlp.experts.down_proj_blocks"),
        gt(f"{prefix}.mlp.experts.down_proj_scales"),
    ).to(dtype=dtype)
    down_bias = gt(f"{prefix}.mlp.experts.down_proj_bias").to(dtype=dtype)

    for expert in range(cfg.num_experts):
        base = f"blocks.{layer}.mlp.experts.{expert}"
        state[f"{base}.W_gate.weight"] = gate_up[expert, :, ::2].T.contiguous()
        if f"{base}.W_gate.bias" in expected:
            state[f"{base}.W_gate.bias"] = gate_up_bias[expert, ::2].contiguous()
        state[f"{base}.W_in.weight"] = gate_up[expert, :, 1::2].T.contiguous()
        if f"{base}.W_in.bias" in expected:
            state[f"{base}.W_in.bias"] = gate_up_bias[expert, 1::2].contiguous()
        state[f"{base}.W_out.weight"] = down[expert].T.contiguous()
        if f"{base}.W_out.bias" in expected:
            state[f"{base}.W_out.bias"] = down_bias[expert].contiguous()

    del gate_up, gate_up_bias, down, down_bias
    return state


def _maybe_bias(
    name: str,
    weight_map: dict[str, str],
    reshape: Any,
    shape: tuple[int, ...],
    dtype: torch.dtype,
    model_path: Path,
) -> torch.Tensor:
    if name in weight_map:
        return reshape(_tensor(name, weight_map, model_path))
    return torch.zeros(shape, dtype=dtype)
