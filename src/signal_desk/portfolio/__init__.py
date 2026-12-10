"""Deterministic paper portfolio simulator and stress testing package."""

from signal_desk.portfolio.simulator import (
    propose_weights_from_forecasts,
    rebalance_portfolio,
)
from signal_desk.portfolio.stress import (
    DEFAULT_STRESS_SCENARIOS,
    compute_holding_stress_breakdown,
    run_default_stress_suite,
    run_stress_test,
)

__all__ = [
    "DEFAULT_STRESS_SCENARIOS",
    "compute_holding_stress_breakdown",
    "propose_weights_from_forecasts",
    "rebalance_portfolio",
    "run_default_stress_suite",
    "run_stress_test",
]
