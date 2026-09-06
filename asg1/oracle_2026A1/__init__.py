"""E0 230 Computational Methods of Optimization -- Assignment 1 oracle.

Call every function with the last five digits of your SR number.

    from oracle_2026A1 import oq2f, oq2g, oq2A, oq2B, oq3, oq3A, oq3At, oq4

Do not modify this folder. Its contents are checked at import time.
"""
from ._core import (
    oq1,
    oq2f,
    oq2g,
    oq2A,
    oq2B,
    oq3,
    oq3A,
    oq3At,
    oq4,
    oracle_calls,
    reset_calls,
)

__all__ = [
    "oq1", "oq2f", "oq2g", "oq2A", "oq2B", "oq3", "oq3A", "oq3At", "oq4",
    "oracle_calls", "reset_calls",
]
__version__ = "2026.1"
