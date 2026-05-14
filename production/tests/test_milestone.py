import torch

from pearlygates.metrics import BaselineMetrics
from pearlygates.milestone import attention_path_interventions


class Hook:
    def __init__(self, name: str) -> None:
        self.name = name


class FakeCfg:
    n_layers = 1


class FakeModel:
    cfg = FakeCfg()

    def __init__(self) -> None:
        self.hook_dict = {
            "blocks.0.attn.hook_pattern": object(),
            "blocks.0.attn.hook_q": object(),
            "blocks.0.attn.hook_k": object(),
            "blocks.0.attn.hook_v": object(),
            "blocks.0.attn.hook_z": object(),
        }

    def to_single_token(self, token: str) -> int:
        return {" target": 0, " distractor": 1}[token]

    def run_with_hooks(self, _prompt: str, *, fwd_hooks):
        for hook_name, hook_fn in fwd_hooks:
            if hook_name.endswith("hook_pattern"):
                act = torch.zeros(1, 2, 4, 4)
            else:
                act = torch.zeros(1, 4, 2, 3)
            hook_fn(act, Hook(hook_name))
        logits = torch.zeros(1, 1, 2)
        logits[0, -1, 0] = 2.0
        logits[0, -1, 1] = 0.5
        return logits


def test_attention_path_interventions_emit_component_rows():
    donor_cache = {
        "blocks.0.attn.hook_pattern": torch.ones(1, 2, 6, 6),
        "blocks.0.attn.hook_q": torch.ones(1, 6, 2, 3),
        "blocks.0.attn.hook_k": torch.ones(1, 6, 2, 3),
        "blocks.0.attn.hook_v": torch.ones(1, 6, 2, 3),
        "blocks.0.attn.hook_z": torch.ones(1, 6, 2, 3),
    }
    baseline = BaselineMetrics(
        clean_tgt=3.0,
        corrupt_tgt=1.0,
        clean_dist=0.0,
        corrupt_dist=0.0,
        clean_margin=3.0,
        corrupt_margin=1.0,
    )

    rows = attention_path_interventions(
        FakeModel(),
        "corrupt",
        donor_cache,
        baseline,
        target_token=" target",
        distractor_token=" distractor",
        layers=[0],
        components=["pattern", "value", "q", "k", "qk", "qkv", "pattern_value", "z"],
    )

    assert [row.component for row in rows] == ["pattern", "value", "q", "k", "qk", "qkv", "pattern_value", "z"]
    assert all(not row.skipped_reason for row in rows)
    assert all(row.nt == 0.5 for row in rows)
