"""
Structural causal model: fit equations to the discovered graph, then intervene.

This is where correlation and causation actually come apart.

A predictive model answers ``E[Y | X = x]`` -- what Y looks like among the
windows where X happened to be x. An intervention asks ``E[Y | do(X = x)]`` --
what Y becomes if we *set* X to x and leave every other mechanism alone. The
two differ whenever X shares a cause with Y, or sits downstream of it.

Implementing do() on a DAG is mechanical once the graph is known: override the
intervened variable, discard the equation that normally produces it, and
propagate through the remaining equations in topological order. The work is all
in having the right graph, which is why discovery comes first.

Baseline and intervened outcomes are both obtained by propagation, never by
mixing an observed baseline with a propagated counterfactual. Propagating sets
noise to zero; an observed value contains it. Differencing the two would report
that noise as an intervention effect.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .discover import CausalModel


@dataclass
class Equation:
    """One structural equation: node = intercept + sum(coef * parents) + noise."""

    node: str
    intercept: float
    coef: dict[str, float]
    resid_sd: float
    r2: float

    @property
    def is_root(self) -> bool:
        return not self.coef


@dataclass
class FittedSCM:
    equations: dict[str, Equation]
    order: list[str]
    model: CausalModel
    outcome: str

    # ------------------------------------------------------------------
    # intervention
    # ------------------------------------------------------------------
    def propagate(
        self,
        baseline: dict[str, float],
        interventions: dict[str, float] | None = None,
        rng: np.random.Generator | None = None,
    ) -> dict[str, float]:
        """
        Expected value of every variable under ``do(interventions)``.

        Root variables keep their baseline value unless intervened on; every
        other variable is recomputed from its fitted equation. Setting the
        noise term to zero is what makes this an *expectation* rather than one
        sampled trajectory.

        Pass ``rng`` to draw the residuals instead of zeroing them. That is
        needed whenever the quantity of interest is a *probability* rather than
        the risk index: failure probability is a sigmoid of risk, and
        ``E[sigmoid(risk)]`` is not ``sigmoid(E[risk])``. Zero-noise
        propagation gives the second, so comparing it against a real plant's
        observed failure rate would show a gap that is Jensen's inequality
        rather than model error.
        """
        do = dict(interventions or {})
        unknown = set(do) - set(self.equations)
        if unknown:
            raise ValueError(f"cannot intervene on unknown variables: {sorted(unknown)}")

        values: dict[str, float] = {}
        for node in self.order:
            equation = self.equations[node]
            if node in do:
                values[node] = float(do[node])
            elif equation.is_root:
                values[node] = float(baseline[node])
            else:
                values[node] = equation.intercept + sum(
                    weight * values[parent] for parent, weight in equation.coef.items()
                )
                if rng is not None:
                    values[node] += rng.normal(0.0, equation.resid_sd)
        return values

    def effect(
        self,
        baseline: dict[str, float],
        interventions: dict[str, float],
        outcome: str | None = None,
    ) -> float:
        """Change in the outcome caused by an intervention, against do-nothing."""
        target = outcome or self.outcome
        before = self.propagate(baseline)[target]
        after = self.propagate(baseline, interventions)[target]
        return after - before

    def nudge(self, baseline: dict[str, float], name: str, delta: float) -> dict[str, float]:
        """
        A do() that moves one variable by ``delta`` from where the model says
        it currently sits.

        The reference point has to be the *propagated* value, not the observed
        one. For a variable with parents the two differ by that window's
        residual noise, and differencing an observed start against a propagated
        end reports the noise as part of the intervention's effect -- which
        flips the sign on weak levers.
        """
        return {name: self.propagate(baseline)[name] + delta}

    def effect_on_failure_probability(
        self,
        baseline: dict[str, float],
        interventions: dict[str, float],
    ) -> tuple[float, float]:
        """
        Failure probability before and after an intervention.

        ``failure_risk`` is on the logit scale, so a change in risk is not a
        change in probability -- the same shift matters far more near 50% than
        near 2%. Converting here keeps that distinction explicit instead of
        quoting logit deltas at an engineer.
        """
        before = self.propagate(baseline)[self.outcome]
        after = self.propagate(baseline, interventions)[self.outcome]
        sigmoid = lambda z: 1.0 / (1.0 + np.exp(-z))
        return float(sigmoid(before)), float(sigmoid(after))

    # ------------------------------------------------------------------
    # the headline comparison
    # ------------------------------------------------------------------
    def correlation_vs_causation(
        self,
        frame: pd.DataFrame,
        baseline: dict[str, float] | None = None,
    ) -> pd.DataFrame:
        """
        Per variable: how strongly it correlates with failure, and what
        actually happens to failure if you move it.

        Effects are quoted per one standard deviation so that variables in
        L/min, degrees and hours can be ranked on one axis. A variable with no
        directed path to the outcome gets exactly zero -- not a small number,
        zero -- because the graph says intervening on it cannot propagate
        anywhere near the outcome.
        """
        if baseline is None:
            baseline = frame.mean().to_dict()

        rows = []
        for name in frame.columns:
            if name == self.outcome:
                continue

            correlation = float(frame[name].corr(frame[self.outcome]))
            sd = float(frame[name].std())
            reachable = self.model.has_path(name, self.outcome)

            if reachable:
                nudged = self.nudge(baseline, name, sd)
                causal = self.effect(baseline, nudged)
                prob_before, prob_after = self.effect_on_failure_probability(baseline, nudged)
                delta_prob = prob_after - prob_before
            else:
                causal = 0.0
                delta_prob = 0.0

            rows.append(
                {
                    "variable": name,
                    "correlation": correlation,
                    "causal_effect_per_sd": causal,
                    "delta_failure_prob_per_sd": delta_prob,
                    "has_causal_path": reachable,
                    "verdict": _verdict(correlation, causal, reachable),
                }
            )

        table = pd.DataFrame(rows)
        return table.sort_values("correlation", key=abs, ascending=False).reset_index(drop=True)


def _verdict(correlation: float, causal: float, reachable: bool) -> str:
    """One-word read on each variable, for the dashboard."""
    strong_correlation = abs(correlation) >= 0.4
    if not reachable:
        return "CORRELATED, NOT CAUSAL" if strong_correlation else "unrelated"
    if abs(causal) < 1e-6:
        return "no effect"
    if strong_correlation:
        return "causal lever"
    return "WEAK SIGNAL, REAL LEVER"


def fit(frame: pd.DataFrame, model: CausalModel, outcome: str = "failure_risk") -> FittedSCM:
    """
    Least squares for each node on its discovered parents.

    Linear because the plant's mechanisms are linear and because a linear fit
    makes the do() propagation auditable: every number in a recommendation
    traces back to a coefficient an engineer can argue with. A nonlinear fit
    would predict better and explain worse, and explanation is the deliverable
    here. The limitation is stated in the README rather than hidden.
    """
    equations: dict[str, Equation] = {}

    for node in model.variables:
        parents = model.parents(node)
        y = frame[node].to_numpy(dtype=float)

        if not parents:
            equations[node] = Equation(node, float(y.mean()), {}, float(y.std()), 0.0)
            continue

        X = np.column_stack([np.ones(len(frame))] + [frame[p].to_numpy(dtype=float) for p in parents])
        beta, *_ = np.linalg.lstsq(X, y, rcond=None)
        residual = y - X @ beta
        total_var = float(np.var(y))

        equations[node] = Equation(
            node=node,
            intercept=float(beta[0]),
            coef={p: float(b) for p, b in zip(parents, beta[1:])},
            resid_sd=float(np.std(residual)),
            r2=float(1.0 - np.var(residual) / total_var) if total_var > 0 else 0.0,
        )

    return FittedSCM(
        equations=equations,
        order=model.topological_order(),
        model=model,
        outcome=outcome,
    )


def worst_window(
    merged: pd.DataFrame,
    fitted: "FittedSCM | None" = None,
    outcome: str = "failure_risk",
    quantile: float = 0.99,
    sample_stride: int = 10,
) -> dict[str, float]:
    """
    A concrete high-risk operating point to reason about.

    "The machine is at 60% failure probability, what do we change?" is the
    question an operator actually has, and averages hide it.

    With a fitted model, windows are ranked by *predicted* risk rather than
    observed risk. The distinction matters: the worst observed window is partly
    the worst noise draw, and the model will correctly say its expected risk is
    far lower -- which makes the headline number collapse the moment anyone
    looks at it. Ranking by prediction picks a window that is dangerous because
    of where the machine is *set*, which is the only kind of danger an
    intervention can do anything about.
    """
    numeric = [c for c in merged.columns if pd.api.types.is_numeric_dtype(merged[c])]

    if fitted is None:
        threshold = merged[outcome].quantile(quantile)
        candidates = merged[merged[outcome] >= threshold]
        row = candidates.iloc[len(candidates) // 2]
        return {c: float(row[c]) for c in numeric}

    sample = merged.iloc[::sample_stride]
    predicted = np.array(
        [fitted.propagate({c: float(r[c]) for c in numeric})[outcome] for _, r in sample.iterrows()]
    )
    cutoff = np.quantile(predicted, quantile)
    picked = np.flatnonzero(predicted >= cutoff)
    row = sample.iloc[int(picked[len(picked) // 2])]
    return {c: float(row[c]) for c in numeric}


if __name__ == "__main__":
    from .discover import discover
    from .ingest import discovery_frame, merge_events
    from .plant import CONTROLLABLE, failure_probability, simulate

    sensors, events = simulate()
    merged = merge_events(sensors, events)
    frame, _ = discovery_frame(merged)
    model = discover(frame)
    fitted = fit(frame, model)

    print("=== fitted equations (discovered parents only) ===")
    for node in fitted.order:
        eq = fitted.equations[node]
        if eq.is_root:
            print(f"  {node:16s} = root, mean {eq.intercept:8.2f}")
        else:
            terms = "  ".join(f"{w:+.4f}*{p}" for p, w in eq.coef.items())
            print(f"  {node:16s} = {eq.intercept:+8.3f}  {terms}   (R2={eq.r2:.3f})")

    baseline = worst_window(merged, fitted)
    print(f"\n=== baseline: a high-risk window ===")
    # Report the model's predicted risk, not the window's observed value. The
    # observed one carries that window's noise, so it disagrees with every
    # other entry point -- which reads as a bug when the outputs sit together.
    predicted_risk = fitted.propagate(baseline)[fitted.outcome]
    print(f"  predicted failure_risk {predicted_risk:+.2f}  ->  "
          f"failure probability {failure_probability(predicted_risk):.1%}")
    for lever in CONTROLLABLE:
        print(f"  {lever:14s} {baseline[lever]:8.1f}")

    print("\n=== correlation vs causation ===")
    table = fitted.correlation_vs_causation(frame, baseline)
    print(table.to_string(index=False, float_format=lambda v: f"{v:8.3f}"))
