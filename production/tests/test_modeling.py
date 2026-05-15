import sys
import types

import pytest

from pearlygates.config import ModelConfig
from pearlygates.modeling import load_hooked_transformer


def test_bridge_loader_retries_without_unsupported_n_ctx(monkeypatch):
    calls = []

    class FakeBridge:
        @staticmethod
        def boot_transformers(name, **kwargs):
            calls.append((name, dict(kwargs)))
            if "n_ctx" in kwargs:
                raise ValueError(f"Cannot apply n_ctx={kwargs['n_ctx']}: no recognized context-length field")
            return {"name": name, "kwargs": kwargs}

    fake_parent = types.ModuleType("transformer_lens")
    fake_bridge_mod = types.ModuleType("transformer_lens.model_bridge")
    fake_bridge_mod.TransformerBridge = FakeBridge
    monkeypatch.setitem(sys.modules, "transformer_lens", fake_parent)
    monkeypatch.setitem(sys.modules, "transformer_lens.model_bridge", fake_bridge_mod)

    with pytest.warns(RuntimeWarning, match="retrying without n_ctx"):
        model = load_hooked_transformer(
            ModelConfig(
                name="google/gemma-3-4b-it",
                device="cpu",
                dtype="float32",
                loader="bridge",
                n_ctx=4096,
            )
        )

    assert model["name"] == "google/gemma-3-4b-it"
    assert len(calls) == 2
    assert calls[0][1]["n_ctx"] == 4096
    assert "n_ctx" not in calls[1][1]
