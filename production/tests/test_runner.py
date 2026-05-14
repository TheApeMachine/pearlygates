import torch

from pearlygates.config import RunConfig
from pearlygates.runner import PearlyGatesRunner
from pearlygates.specs import BenchmarkSpec


class FakeSelectionModel:
    def __init__(self) -> None:
        self.token_ids = {" good": 0, " bad": 1}
        self.prompt_logits = {
            "clean": (10.0, 2.0),
            "corrupt": (5.0, 7.0),
        }

    def to_single_token(self, token: str) -> int:
        return self.token_ids[token]

    def run_with_cache(self, prompt: str):
        target, distractor = self.prompt_logits[prompt]
        logits = torch.zeros((1, 1, 2), dtype=torch.float32)
        logits[0, -1, self.token_ids[" good"]] = target
        logits[0, -1, self.token_ids[" bad"]] = distractor
        return logits, {}


def test_worldline_surface_selection_keeps_patchable_configured_prompt():
    spec = BenchmarkSpec(
        id="fake_worldline",
        domain="worldline_causality",
        clean_prompt="clean",
        corrupt_prompt="corrupt",
        target_token=" good",
        distractor_token=" bad",
    )
    runner = PearlyGatesRunner(FakeSelectionModel(), RunConfig())

    selected, rows, skipped = runner.select_worldline_patch_surfaces([spec])

    assert not skipped
    assert selected[0].corrupt_prompt == "corrupt"
    assert rows[0]["selected"]
    assert rows[0]["eligible"]
    assert rows[0]["target_gap"] == 5.0
