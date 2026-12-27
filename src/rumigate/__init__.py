"""RumiGate — Verification-Gated Monotonic Rumination for Lower-Tier AI Models."""

__version__ = "1.0.0"

from rumigate.engine import (
    ORTHOGONAL_LENSES,
    RumiGateConfig,
    RumiGateEngine,
    RuminationResult,
    RuminationRound,
)
from rumigate.verifiers.base import CompositeVerifier, VerificationResult, Verifier

__all__ = [
    "__version__",
    "ORTHOGONAL_LENSES",
    "CompositeVerifier",
    "RumiGateConfig",
    "RumiGateEngine",
    "RuminationResult",
    "RuminationRound",
    "VerificationResult",
    "Verifier",
]
