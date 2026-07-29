"""Optional native acceleration boundary for policy scoring kernels.

The extension is intentionally stateless: callers retain Python-owned policy
state and pass primitive numeric sequences for each normal-path decision.
"""

from __future__ import annotations

from collections.abc import Sequence

try:
    from ._native import select_contextual_queue_aware_ucb as _select_contextual_queue_aware_ucb
    from ._native import (
        _select_contextual_queue_aware_ucb_prepared as _select_contextual_queue_aware_ucb_prepared,
    )
except ImportError as error:
    NATIVE_AVAILABLE = False
    _NATIVE_IMPORT_ERROR = error
else:
    NATIVE_AVAILABLE = True
    _NATIVE_IMPORT_ERROR = None


def native_select_server_index(
    means: Sequence[float],
    observation_counts: Sequence[int],
    outstanding_counts: Sequence[int],
    total_context_observations: int,
    alpha: float,
) -> int:
    """Return the exact normal-path winner from the optional C++ extension.

    The extension validates public-call input safety. The contextual policy
    avoids redundant Python-side checks because it already establishes its
    normal-path invariants before calling this wrapper.
    """
    if not NATIVE_AVAILABLE:
        raise RuntimeError(
            "native Contextual Queue-Aware UCB support is unavailable; "
            "install the project with a working C++ compiler and pybind11"
        ) from _NATIVE_IMPORT_ERROR
    return _select_contextual_queue_aware_ucb(
        means,
        observation_counts,
        outstanding_counts,
        total_context_observations,
        alpha,
    )


def _native_select_server_index_prepared(
    means: list[float],
    observation_counts: list[int],
    outstanding_counts: list[int],
    total_context_observations: int,
    alpha: float,
) -> int:
    """Call the internal fast path with policy-owned, valid Python lists.

    This is intentionally private. ``native_select_server_index`` remains the
    validating public boundary, while the policy avoids repeating validation
    after its cold-start and feedback rules have established the invariants.
    """
    return _select_contextual_queue_aware_ucb_prepared(
        means,
        observation_counts,
        outstanding_counts,
        total_context_observations,
        alpha,
    )
