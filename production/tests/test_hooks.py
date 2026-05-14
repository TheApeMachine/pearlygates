import torch

from pearlygates.hooks import suffix_sequence_patch_from_cache


class Hook:
    def __init__(self, name: str) -> None:
        self.name = name


def test_suffix_sequence_patch_aligns_tail_positions():
    hook_name = "blocks.0.attn.hook_v"
    donor = torch.arange(1 * 6 * 2 * 3, dtype=torch.float32).reshape(1, 6, 2, 3)
    run = torch.zeros(1, 4, 2, 3)

    hook = suffix_sequence_patch_from_cache({hook_name: donor}, hook_name)
    out = hook(run, Hook(hook_name))

    assert torch.equal(out[:, :, :, :], donor[:, -4:, :, :])
    assert torch.equal(run, torch.zeros_like(run))


def test_suffix_sequence_patch_can_patch_only_final_position():
    hook_name = "blocks.0.attn.hook_q"
    donor = torch.arange(1 * 6 * 2 * 3, dtype=torch.float32).reshape(1, 6, 2, 3)
    run = torch.zeros(1, 4, 2, 3)

    hook = suffix_sequence_patch_from_cache({hook_name: donor}, hook_name, final_only=True)
    out = hook(run, Hook(hook_name))

    assert torch.equal(out[:, :-1, :, :], torch.zeros(1, 3, 2, 3))
    assert torch.equal(out[:, -1:, :, :], donor[:, -1:, :, :])
