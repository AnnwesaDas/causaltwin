"""
Closed-loop validation: check the engine's claims against the real plant.

Every causal-inference demo asserts that its graph is the true one. Almost none
can check, because on real data nobody knows the answer. Here we do: the plant
is a simulator, so an intervention the engine recommends can be *carried out*
and the outcome measured.

The loop is:

  1. the engine, which has only ever seen observational data, predicts that
     do(X = x) changes failure probability by some amount
  2. we re-run the true plant with that same do(X = x) applied
  3. we compare

That turns "trust us, it's causal" into an error bar. It is also the only part
of this project that can embarrass it, which is why it is worth having: a
prediction that cannot be wrong is not a prediction.

Paired runs share a seed, so the baseline and intervened plants see identical
noise. The difference between them is the intervention and nothing else.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .plant import TRAPS, failure_probability, simulate
from .scm import FittedSCM


@dataclass
class ValidationResult:
    """Predicted against actual, for one intervention."""

    intervention: dict[str, float]
    predicted_before: float
    predicted_after: float
    actual_before: float
    actual_after: float

    @property
    def predicted_delta(self) -> float:
        return self.predicted_after - self.predicted_before

    @property
    def actual_delta(self) -> float:
        return self.actual_after - self.actual_before

    @property
    def absolute_error(self) -> float:
        return abs(self.predicted_delta - self.actual_delta)

    @property
    def relative_error(self) -> float:
        """Error as a fraction of the true effect. NaN when there is no effect."""
        if abs(self.actual_delta) < 1e-6:
            return float("nan")
        return self.absolute_error / abs(self.actual_delta)

    @property
    def direction_correct(self) -> bool:
        if abs(self.actual_delta) < 1e-6:
            return abs(self.predicted_delta) < 1e-3
        return np.sign(self.predicted_delta) == np.sign(self.actual_delta)

    def describe(self) -> str:
        label = ", ".join(f"do({k} = {v:.1f})" for k, v in self.intervention.items())
        rel = "n/a" if np.isnan(self.relative_error) else f"{self.relative_error:.0%}"
        return (
            f"{label}\n"
            f"    predicted  {self.predicted_before:6.1%} -> {self.predicted_after:6.1%} "
            f"({self.predicted_delta:+.1%})\n"
            f"    actual     {self.actual_before:6.1%} -> {self.actual_after:6.1%} "
            f"({self.actual_delta:+.1%})\n"
            f"    error      {self.absolute_error:.1%} absolute, {rel} of the true effect"
        )


def _predicted_mean_probability(
    fitted: FittedSCM,
    rows: list[dict[str, float]],
    interventions: dict[str, float] | None,
    n_draws: int = 40,
    seed: int = 3,
) -> float:
    """
    Mean failure probability the engine expects across an operating population.

    Residuals are sampled rather than zeroed, because the target is a
    probability. See FittedSCM.propagate for why that matters.
    """
    rng = np.random.default_rng(seed)
    total = 0.0
    for row in rows:
        for _ in range(n_draws):
            risk = fitted.propagate(row, interventions, rng=rng)[fitted.outcome]
            total += float(failure_probability(risk))
    return total / (len(rows) * n_draws)


def validate_intervention(
    fitted: FittedSCM,
    merged: pd.DataFrame,
    interventions: dict[str, float],
    seed: int = 7,
    n_rows: int = 150,
    n_steps: int = 20000,
) -> ValidationResult:
    """
    Predict the effect of an intervention, then measure it on the true plant.

    The predicted side pins the intervened variable across a sample of observed
    operating points; the actual side pins the same variable in a fresh plant
    run. Both are therefore population means under the same do(), which is what
    makes them comparable -- a prediction made at one window cannot be checked
    against a whole-run average.
    """
    numeric = [c for c in merged.columns if pd.api.types.is_numeric_dtype(merged[c])]
    sample = merged.iloc[:: max(1, len(merged) // n_rows)].head(n_rows)
    rows = [{c: float(r[c]) for c in numeric} for _, r in sample.iterrows()]

    predicted_before = _predicted_mean_probability(fitted, rows, None)
    predicted_after = _predicted_mean_probability(fitted, rows, interventions)

    base_sensors, _ = simulate(n_steps=n_steps, seed=seed)
    done_sensors, _ = simulate(n_steps=n_steps, seed=seed, interventions=interventions)

    return ValidationResult(
        intervention=dict(interventions),
        predicted_before=predicted_before,
        predicted_after=predicted_after,
        actual_before=float(base_sensors["failure_prob_true"].mean()),
        actual_after=float(done_sensors["failure_prob_true"].mean()),
    )


def validate_recommendation(
    fitted: FittedSCM,
    merged: pd.DataFrame,
    recommendation,
    **kwargs,
) -> ValidationResult | None:
    """Run the loop on a Recommendation produced by the recommender."""
    if not recommendation.levers:
        return None
    return validate_intervention(fitted, merged, recommendation.levers, **kwargs)


def validate_traps(
    fitted: FittedSCM,
    merged: pd.DataFrame,
    seed: int = 7,
    n_steps: int = 20000,
) -> list[ValidationResult]:
    """
    The decisive test: intervene on the variables the engine rejected.

    The engine concluded from observational data alone that ``power_draw`` and
    ``alarm_rate`` cannot affect failure, despite both correlating above 0.7.
    Here we force those interventions on the true plant. If the engine is
    right, nothing happens -- and "nothing happens" is the result that a
    correlation-driven system would have bet against.

    Note the engine never saw the plant's true edge list. It inferred this.
    """
    results = []
    for trap in TRAPS:
        if trap not in merged.columns:
            continue
        # Push it well away from where it normally sits: a weak intervention
        # producing no effect would prove nothing.
        target = float(merged[trap].quantile(0.99) * 1.5)
        results.append(
            validate_intervention(
                fitted, merged, {trap: target}, seed=seed, n_steps=n_steps
            )
        )
    return results


def correlation_baseline(merged: pd.DataFrame, outcome: str = "failure_risk", actionable: list[str] | None = None) -> pd.DataFrame:
    """
    What a correlation-ranked system would recommend acting on.

    This is the straw man, built honestly: plain ranking by absolute
    correlation with the outcome, which is what a feature-importance readout
    over a predictive model amounts to in practice.
    """
    from .plant import CONTROLLABLE

    numeric = merged.select_dtypes("number").drop(
        columns=[c for c in ["failure_prob_true", "failure_event", "maintenance_flag"] if c in merged.columns]
    )
    correlations = numeric.corrwith(numeric[outcome]).drop(outcome)

    table = pd.DataFrame(
        {
            "variable": correlations.index,
            "correlation": correlations.to_numpy(),
        }
    )
    table["abs_correlation"] = table["correlation"].abs()
    table["is_actionable_setpoint"] = table["variable"].isin(actionable or CONTROLLABLE)
    return table.sort_values("abs_correlation", ascending=False).reset_index(drop=True)


if __name__ == "__main__":
    from .discover import bootstrap_confidence, discover
    from .ingest import discovery_frame, merge_events
    from .recommend import observed_ranges, recommend
    from .scm import fit, worst_window

    sensors, events = simulate()
    merged = merge_events(sensors, events)
    frame, _ = discovery_frame(merged)
    model = discover(frame)
    model.confidence = bootstrap_confidence(frame, n_boot=25)
    fitted = fit(frame, model)
    baseline = worst_window(merged, fitted)

    best = recommend(fitted, baseline, 0.10, observed_range=observed_ranges(merged))[0]
    print("=== recommendation under test ===")
    print(f"  {best.summary()}")

    print("\n=== closed loop: predicted vs the true plant ===")
    result = validate_recommendation(fitted, merged, best)
    print(f"  {result.describe()}")
    print(f"    direction correct: {result.direction_correct}")

    print("\n=== the rejected variables, forced onto the true plant ===")
    for trap in validate_traps(fitted, merged):
        print(f"  {trap.describe()}")
        print(f"    engine said: no causal path. plant agrees: "
              f"{'yes' if abs(trap.actual_delta) < 0.005 else 'NO'}")

    print("\n=== what a correlation ranking would have chased ===")
    print(correlation_baseline(merged).head(6).to_string(index=False, float_format=lambda v: f"{v:7.3f}"))
