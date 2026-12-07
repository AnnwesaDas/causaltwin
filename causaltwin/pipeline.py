"""
One assembled engine, built once.

Six call sites need the same sequence -- simulate, ingest, discover, bootstrap,
fit, pick a baseline -- so it lives here rather than being retyped with small
differences in each of them.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from .discover import CausalModel, bootstrap_confidence, discover, score
from .ingest import discovery_frame, merge_events
from .plant import TRUE_EDGES, simulate
from .recommend import observed_ranges
from .scm import FittedSCM, fit, worst_window


@dataclass
class Twin:
    """Everything the dashboard, the tests and the demo need."""

    sensors: pd.DataFrame
    events: pd.DataFrame
    merged: pd.DataFrame
    frame: pd.DataFrame
    ingest_report: dict
    model: CausalModel
    fitted: FittedSCM
    baseline: dict[str, float]
    ranges: dict[str, tuple[float, float]]
    recovery: dict


def build(
    n_steps: int = 20000,
    seed: int = 7,
    n_boot: int = 25,
    alpha: float = 0.01,
) -> Twin:
    """Run the whole pipeline and return the assembled twin."""
    sensors, events = simulate(n_steps=n_steps, seed=seed)
    merged = merge_events(sensors, events)
    frame, report = discovery_frame(merged)

    model = discover(frame, alpha=alpha)
    model.confidence = bootstrap_confidence(frame, n_boot=n_boot, alpha=alpha)

    fitted = fit(frame, model)

    return Twin(
        sensors=sensors,
        events=events,
        merged=merged,
        frame=frame,
        ingest_report=report,
        model=model,
        fitted=fitted,
        baseline=worst_window(merged, fitted),
        ranges=observed_ranges(merged),
        # Scoring is the one place the oracle is consulted, and only to grade
        # a graph that was already built without it.
        recovery=score(model.edges, TRUE_EDGES, model.variables),
    )
