"""PearlyGates: structured activation-patching experiments for clean/corrupt contrasts."""

from .metrics import PatchResult
from .specs import BenchmarkSpec, FalsificationPrompt

__all__ = ["BenchmarkSpec", "FalsificationPrompt", "PatchResult"]
__version__ = "0.1.0"
