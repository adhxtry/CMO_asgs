"""E0 230 Computational Methods of Optimization, Assignment 3 oracle.

    from oracle_2026A3 import oq1y, oq1A, oq1At, oracle_calls, reset_calls, oq2, report
    from oracle_2026A3 import M, GAMMA

Do not modify this folder.
"""
from ._core import (
    oq1y,
    oq1A,
    oq1At,
    oracle_calls,
    reset_calls,
    oq2,
    report,
)

M = 1000        # number of points in Question 2
GAMMA = 1.0     # Gaussian kernel parameter in Question 2

__all__ = [
    "oq1y", "oq1A", "oq1At",
    "oracle_calls", "reset_calls",
    "oq2", "report", "M", "GAMMA",
]
__version__ = "2026.3"
