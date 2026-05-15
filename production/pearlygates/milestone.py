"""Optional milestone interpreters: frozen attention and pretrained SAELens transfer."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Any

import torch

from .hooks import frozen_pattern_hooks_from_cache, suffix_sequence_patch_from_cache
from .metrics import BaselineMetrics
from .patching import patch_metrics


@dataclass(frozen=True)
class FrozenAttentionResult:
    layers: list[int]
    target_logit: float
    margin: float
    nt: float
    nm: float

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class AttentionPathResult:
    component: str
    layers: list[int]
    hook_names: str
    target_logit: float
    margin: float
    nt: float
    nm: float
    skipped_reason: str = ""

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class SaeLensTransferResult:
    hook_name: str
    topk: int
    target_logit: float
    margin: float
    nt: float
    nm: float
    skipped_reason: str = ""
    release: str = ""
    sae_id: str = ""
    latent_dim: int = 0
    selected_latents: str = ""
    mean_abs_latent_delta: float = float("nan")
    top_abs_latent_delta_mean: float = float("nan")
    max_abs_latent_delta: float = float("nan")

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def frozen_attention_patch(
    model: Any,
    corrupt_prompt: str,
    clean_cache: Any,
    baseline: BaselineMetrics,
    *,
    target_token: str,
    distractor_token: str,
    layers: Sequence[int],
) -> FrozenAttentionResult:
    patch_layers = list(layers)
    logits = model.run_with_hooks(corrupt_prompt, fwd_hooks=frozen_pattern_hooks_from_cache(clean_cache, patch_layers))
    target_token_id = model.to_single_token(target_token)
    distractor_token_id = model.to_single_token(distractor_token)
    tgt, dist, margin, nt, nm = patch_metrics(
        model,
        logits,
        target_token_id,
        distractor_token_id,
        baseline,
        direction="denoise",
    )
    return FrozenAttentionResult(layers=patch_layers, target_logit=tgt, margin=margin, nt=nt, nm=nm)


def _attention_path_hook_specs(component: str, layers: Sequence[int]) -> list[tuple[str, str, bool]]:
    component = component.lower().strip()
    atoms_by_component = {
        "pattern": ["pattern"],
        "value": ["v"],
        "v": ["v"],
        "q": ["q"],
        "k": ["k"],
        "qk": ["q", "k"],
        "qkv": ["q", "k", "v"],
        "pattern_value": ["pattern", "v"],
        "pattern+value": ["pattern", "v"],
        "z": ["z"],
    }
    atoms = atoms_by_component.get(component)
    if atoms is None:
        raise ValueError(f"unknown attention path component: {component}")
    specs: list[tuple[str, str, bool]] = []
    for layer in layers:
        for atom in atoms:
            if atom == "pattern":
                specs.append((f"blocks.{layer}.attn.hook_pattern", atom, False))
            elif atom == "q":
                specs.append((f"blocks.{layer}.attn.hook_q", atom, True))
            elif atom in {"k", "v"}:
                specs.append((f"blocks.{layer}.attn.hook_{atom}", atom, False))
            elif atom == "z":
                specs.append((f"blocks.{layer}.attn.hook_z", atom, True))
    return specs


def attention_path_interventions(
    model: Any,
    corrupt_prompt: str,
    clean_cache: Any,
    baseline: BaselineMetrics,
    *,
    target_token: str,
    distractor_token: str,
    layers: Sequence[int],
    components: Sequence[str],
) -> list[AttentionPathResult]:
    """Patch attention-path components from clean into corrupt runs.

    Components are interpreted as follows:
    pattern patches the attention probability matrix; q patches only the final
    query vector; k and v patch suffix-aligned key/value source positions; z
    patches the final per-head attention output. Composite components combine
    those hooks in a single corrupt forward pass.
    """

    target_token_id = model.to_single_token(target_token)
    distractor_token_id = model.to_single_token(distractor_token)
    patch_layers = [int(layer) for layer in layers]
    rows: list[AttentionPathResult] = []
    for component in components:
        component_label = component.lower().strip()
        try:
            specs = _attention_path_hook_specs(component_label, patch_layers)
        except ValueError as exc:
            rows.append(
                AttentionPathResult(
                    component=component_label,
                    layers=patch_layers,
                    hook_names="",
                    target_logit=float("nan"),
                    margin=float("nan"),
                    nt=float("nan"),
                    nm=float("nan"),
                    skipped_reason=str(exc),
                )
            )
            continue
        missing = [hook_name for hook_name, _atom, _final_only in specs if hook_name not in model.hook_dict]
        if missing:
            rows.append(
                AttentionPathResult(
                    component=component_label,
                    layers=patch_layers,
                    hook_names=",".join(hook_name for hook_name, _atom, _final_only in specs),
                    target_logit=float("nan"),
                    margin=float("nan"),
                    nt=float("nan"),
                    nm=float("nan"),
                    skipped_reason=f"missing hooks: {','.join(missing)}",
                )
            )
            continue
        hooks = []
        for hook_name, atom, final_only in specs:
            if atom == "pattern":
                hooks.extend(frozen_pattern_hooks_from_cache(clean_cache, [int(hook_name.split('.')[1])]))
            else:
                hooks.append(
                    (
                        hook_name,
                        suffix_sequence_patch_from_cache(clean_cache, hook_name, seq_dim=1, final_only=final_only),
                    )
                )
        logits = model.run_with_hooks(corrupt_prompt, fwd_hooks=hooks)
        tgt, _dist, margin, nt, nm = patch_metrics(
            model,
            logits,
            target_token_id,
            distractor_token_id,
            baseline,
            direction="denoise",
        )
        rows.append(
            AttentionPathResult(
                component=component_label,
                layers=patch_layers,
                hook_names=",".join(hook_name for hook_name, _atom, _final_only in specs),
                target_logit=tgt,
                margin=margin,
                nt=nt,
                nm=nm,
            )
        )
    return rows


def _load_saelens_sae(*, device: torch.device, release: str, sae_id: str, disk: str, dtype: str) -> Any | None:
    try:
        from sae_lens import SAE
    except ImportError:
        return None
    if disk:
        loaded = SAE.load_from_disk(disk, device=str(device))
    elif release and sae_id:
        loaded = SAE.from_pretrained(release=release, sae_id=sae_id, device=str(device), dtype=dtype)
    else:
        return None
    # SAELens versions have used both object and tuple return conventions.
    if isinstance(loaded, tuple):
        return loaded[0]
    return loaded


def _sae_hook_name(sae: Any) -> str | None:
    cfg = getattr(sae, "cfg", None)
    for container in (getattr(cfg, "metadata", None), cfg):
        hook_name = getattr(container, "hook_name", None)
        if isinstance(hook_name, str) and hook_name.strip():
            return hook_name.strip()
    return None


def _encode_sae(sae: Any, x: torch.Tensor) -> torch.Tensor:
    if hasattr(sae, "encode"):
        return sae.encode(x)
    if hasattr(sae, "encoder"):
        return sae.encoder(x)
    raise TypeError("SAE object has neither encode() nor encoder")


def _decode_sae(sae: Any, z: torch.Tensor) -> torch.Tensor:
    if hasattr(sae, "decode"):
        return sae.decode(z)
    if hasattr(sae, "decoder"):
        return sae.decoder(z)
    raise TypeError("SAE object has neither decode() nor decoder")


def make_saelens_transfer_hook(
    sae: Any,
    clean_cache: Any,
    corrupt_cache: Any,
    *,
    hook_name: str,
    k_latents: int,
    info: dict[str, object] | None = None,
):
    target_device = torch.device(next(sae.parameters()).device)

    def _hook(act: torch.Tensor, hook) -> torch.Tensor:
        if hook.name != hook_name:
            return act
        clean = clean_cache[hook_name][:, -1, :].detach().to(device=target_device, dtype=torch.float32)
        corrupt = corrupt_cache[hook_name][:, -1, :].detach().to(device=target_device, dtype=torch.float32)
        run = act[:, -1, :].detach().to(device=target_device, dtype=torch.float32)
        batch_shape = run.shape[:-1]
        d_in = run.shape[-1]
        run_2d = run.reshape(-1, d_in)
        clean_2d = clean.reshape(-1, d_in)
        corrupt_2d = corrupt.reshape(-1, d_in)
        with torch.no_grad():
            z_run = _encode_sae(sae, run_2d)
            z_clean = _encode_sae(sae, clean_2d)
            z_corrupt = _encode_sae(sae, corrupt_2d)
            focus = torch.abs(z_clean - z_corrupt)
            kk = max(1, min(int(k_latents), int(focus.numel())))
            top_values, ix = torch.topk(focus.reshape(-1), kk)
            if info is not None:
                focus_flat = focus.reshape(-1)
                info["latent_dim"] = int(focus_flat.numel())
                info["selected_latents"] = ",".join(str(int(i.item())) for i in ix.detach().cpu())
                info["mean_abs_latent_delta"] = float(focus_flat.mean().item())
                info["top_abs_latent_delta_mean"] = float(top_values.mean().item())
                info["max_abs_latent_delta"] = float(top_values.max().item())
            z_patch = z_run.clone().reshape(-1)
            z_patch[ix] = z_clean.reshape(-1)[ix]
            z_patch = z_patch.reshape_as(z_run)
            recon = _decode_sae(sae, z_patch).reshape(*batch_shape, d_in)
        out = act.clone()
        out[:, -1, :] = recon.to(device=act.device, dtype=act.dtype)
        return out

    return _hook


def saelens_topk_transfer(
    model: Any,
    corrupt_prompt: str,
    clean_cache: Any,
    corrupt_cache: Any,
    baseline: BaselineMetrics,
    *,
    target_token: str,
    distractor_token: str,
    release: str = "",
    sae_id: str = "",
    disk: str = "",
    dtype: str = "float32",
    topk: int = 32,
) -> SaeLensTransferResult:
    device = torch.device(next(model.parameters()).device)
    try:
        sae = _load_saelens_sae(device=device, release=release, sae_id=sae_id, disk=disk, dtype=dtype)
    except Exception as exc:
        return SaeLensTransferResult(
            "",
            topk,
            float("nan"),
            float("nan"),
            float("nan"),
            float("nan"),
            f"SAE load failed: {type(exc).__name__}: {exc}",
            release=release,
            sae_id=sae_id,
        )
    if sae is None:
        return SaeLensTransferResult(
            "",
            topk,
            float("nan"),
            float("nan"),
            float("nan"),
            float("nan"),
            "SAE not configured or sae-lens unavailable",
            release=release,
            sae_id=sae_id,
        )
    hook_name = _sae_hook_name(sae)
    if not hook_name:
        return SaeLensTransferResult(
            "",
            topk,
            float("nan"),
            float("nan"),
            float("nan"),
            float("nan"),
            "SAE metadata has no hook_name",
            release=release,
            sae_id=sae_id,
        )
    if hook_name not in model.hook_dict:
        return SaeLensTransferResult(
            hook_name,
            topk,
            float("nan"),
            float("nan"),
            float("nan"),
            float("nan"),
            "hook not present on model",
            release=release,
            sae_id=sae_id,
        )
    _, probe = model.run_with_cache(corrupt_prompt, names_filter=[hook_name])
    d_activation = int(probe[hook_name].shape[-1])
    if getattr(getattr(sae, "cfg", None), "d_in", None) is not None and int(sae.cfg.d_in) != d_activation:
        return SaeLensTransferResult(
            hook_name,
            topk,
            float("nan"),
            float("nan"),
            float("nan"),
            float("nan"),
            "SAE d_in incompatible with activation dimension",
            release=release,
            sae_id=sae_id,
        )
    info: dict[str, object] = {}
    hook_fn = make_saelens_transfer_hook(
        sae,
        clean_cache,
        corrupt_cache,
        hook_name=hook_name,
        k_latents=topk,
        info=info,
    )
    logits = model.run_with_hooks(corrupt_prompt, fwd_hooks=[(hook_name, hook_fn)])
    target_token_id = model.to_single_token(target_token)
    distractor_token_id = model.to_single_token(distractor_token)
    tgt, dist, margin, nt, nm = patch_metrics(
        model,
        logits,
        target_token_id,
        distractor_token_id,
        baseline,
        direction="denoise",
    )
    return SaeLensTransferResult(
        hook_name,
        topk,
        tgt,
        margin,
        nt,
        nm,
        release=release,
        sae_id=sae_id,
        latent_dim=int(info.get("latent_dim", 0)),
        selected_latents=str(info.get("selected_latents", "")),
        mean_abs_latent_delta=float(info.get("mean_abs_latent_delta", float("nan"))),
        top_abs_latent_delta_mean=float(info.get("top_abs_latent_delta_mean", float("nan"))),
        max_abs_latent_delta=float(info.get("max_abs_latent_delta", float("nan"))),
    )
