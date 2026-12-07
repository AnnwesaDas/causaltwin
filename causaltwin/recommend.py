"""
Intervention recommender: the smallest change that actually fixes the problem.

Predicting a failure is not useful on its own. An operator needs to know which
knob to turn and by how much, and they would rather turn one knob a little than
three knobs a lot -- every change costs throughput, tool life or coolant, and
every change has to be justified to someone.

So "smallest" is measured as a fraction of each lever's usable operating range.
That lets a change in L/min be compared against a change in mm/min without
pretending the raw numbers are commensurable: moving coolant flow by 2 of its
12 available L/min is a sixth of its authority, and moving feed rate by 2 of
its 90 available mm/min is close to free.

Because the fitted model is linear, the required change is solved directly
rather than searched for. There is no optimiser here and no need for one; a
bisection loop would add code and find the same answer.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .plant import CONTROL_LIMITS, CONTROL_UNITS, CONTROLLABLE
from .scm import FittedSCM


def _logit(p: float) -> float:
    p = min(max(p, 1e-9), 1 - 1e-9)
    return float(np.log(p / (1 - p)))


@dataclass
class Recommendation:
    """One proposed intervention, with everything needed to argue about it."""

    levers: dict[str, float]            # absolute values to set
    changes: dict[str, float]           # delta from current
    percent_changes: dict[str, float]   # delta as % of current value
    effort: float                       # total fraction of operating range used
    prob_before: float
    prob_after: float
    feasible: bool
    confidence: float
    explanation: list[str] = field(default_factory=list)
    note: str = ""

    @property
    def risk_reduction(self) -> float:
        return self.prob_before - self.prob_after

    @property
    def extrapolates(self) -> bool:
        """True when any lever is pushed outside the observed operating range."""
        return "extrapolat" in self.note

    @property
    def rank_key(self) -> tuple:
        """
        Sort order for recommendations.

        Staying inside the observed data outranks a marginally smaller change.
        Two options at 64% and 68% of operating range are effectively tied on
        effort, and the tie should go to the one supported by evidence rather
        than by the linear fit's willingness to extrapolate.
        """
        return (self.extrapolates, round(self.effort, 3), -self.confidence)

    def summary(self) -> str:
        if not self.levers:
            return "No single-lever or two-lever intervention reaches the target."
        parts = []
        for name, value in self.levers.items():
            pct = self.percent_changes[name]
            unit = CONTROL_UNITS.get(name, "")
            parts.append(f"{name} {pct:+.0f}% (to {value:.1f} {unit})".strip())
        verb = "reaches" if self.feasible else "falls short of"
        return (
            f"{' and '.join(parts)} -> failure probability "
            f"{self.prob_before:.1%} to {self.prob_after:.1%} ({verb} target)"
        )


def _path_confidence(fitted: FittedSCM, lever: str) -> tuple[float, list[str]]:
    """
    Confidence in a recommendation is the confidence in its weakest link.

    A recommendation is a claim about a chain of mechanisms. If one edge on
    that chain only survives half the bootstrap resamples, the whole
    recommendation is a half-confident claim however solid the other edges
    are, and quoting a tidy percentage on top of it would be false precision.
    """
    model = fitted.model
    paths = model.paths(lever, fitted.outcome)
    if not paths:
        return 0.0, []

    best = 0.0
    explanation = []
    for path in paths:
        edges = list(zip(path, path[1:]))
        strengths = [model.confidence.get(e, float("nan")) for e in edges]
        known = [s for s in strengths if not np.isnan(s)]
        weakest = min(known) if known else float("nan")
        if not np.isnan(weakest):
            best = max(best, weakest)
        arrow = " -> ".join(path)
        if np.isnan(weakest):
            explanation.append(arrow)
        else:
            explanation.append(f"{arrow}   (weakest edge {weakest:.0%})")

    return best, explanation


def _solve_single(
    fitted: FittedSCM,
    baseline: dict[str, float],
    lever: str,
    target_logit: float,
    current_logit: float,
) -> tuple[float, float] | None:
    """
    Required change in one lever, and its per-unit slope.

    Linear model, so one probe gives the slope and the rest is division.
    Returns None when the lever has no causal path or no measurable slope.
    """
    slope = fitted.effect(baseline, fitted.nudge(baseline, lever, 1.0))
    if abs(slope) < 1e-9:
        return None

    needed = (target_logit - current_logit) / slope
    return needed, slope


def _extrapolation_note(name: str, value: float, observed: dict | None) -> str:
    """
    Say so when a recommendation leaves the data behind.

    A linear fit will happily extrapolate past anything it was trained on, and
    the arithmetic looks identical either way. An operator deserves to know
    that "set coolant to 16.3" rests on no observation above 16.0, because that
    is the difference between interpolating a known mechanism and guessing.
    """
    if not observed or name not in observed:
        return ""
    low, high = observed[name]
    unit = CONTROL_UNITS.get(name, "")
    if value > high:
        return f"extrapolates {value - high:.1f} {unit} above the observed range (max {high:.1f})".strip()
    if value < low:
        return f"extrapolates {low - value:.1f} {unit} below the observed range (min {low:.1f})".strip()
    return ""


def recommend(
    fitted: FittedSCM,
    baseline: dict[str, float],
    target_probability: float = 0.10,
    levers: list[str] | None = None,
    observed_range: dict[str, tuple[float, float]] | None = None,
) -> list[Recommendation]:
    """
    Rank interventions that bring failure probability to the target.

    Single levers first. Only if none can reach the target alone do we consider
    pairs, and then the required change is split between them in proportion to
    how much authority each has -- so the pair recommendation does not quietly
    max out one lever before touching the second.
    """
    candidates = levers or CONTROLLABLE
    current_logit = fitted.propagate(baseline)[fitted.outcome]
    current_prob = 1.0 / (1.0 + np.exp(-current_logit))
    target_logit = _logit(target_probability)

    if current_prob <= target_probability:
        return [
            Recommendation(
                levers={}, changes={}, percent_changes={}, effort=0.0,
                prob_before=current_prob, prob_after=current_prob,
                feasible=True, confidence=1.0,
                note="Already below target; no intervention needed.",
            )
        ]

    results: list[Recommendation] = []

    # ---------------- single lever ----------------
    slopes: dict[str, float] = {}
    for lever in candidates:
        solved = _solve_single(fitted, baseline, lever, target_logit, current_logit)
        if solved is None:
            continue
        needed, slope = solved
        slopes[lever] = slope

        low, high = CONTROL_LIMITS[lever]
        current = baseline[lever]
        proposed = float(np.clip(current + needed, low, high))
        applied = proposed - current
        if abs(applied) < 1e-9:
            continue

        prob_before, prob_after = fitted.effect_on_failure_probability(baseline, {lever: proposed})
        confidence, explanation = _path_confidence(fitted, lever)

        results.append(
            Recommendation(
                levers={lever: proposed},
                changes={lever: applied},
                percent_changes={lever: 100.0 * applied / current if current else float("nan")},
                effort=abs(applied) / (high - low),
                prob_before=prob_before,
                prob_after=prob_after,
                feasible=prob_after <= target_probability + 1e-6,
                confidence=confidence,
                explanation=explanation,
                note="; ".join(
                    n for n in [
                        "" if prob_after <= target_probability + 1e-6
                        else f"{lever} saturates at its limit of {proposed:.1f} "
                             f"{CONTROL_UNITS.get(lever, '')}".strip(),
                        _extrapolation_note(lever, proposed, observed_range),
                    ] if n
                ),
            )
        )

    feasible = [r for r in results if r.feasible]
    if feasible:
        return sorted(feasible, key=lambda r: r.rank_key) + sorted(
            (r for r in results if not r.feasible), key=lambda r: -r.risk_reduction
        )

    # ---------------- two levers ----------------
    # Nothing reaches the target alone. Share the required logit change between
    # pairs, weighted by each lever's total authority over its own range, so
    # both move by a comparable fraction of what they have available.
    pairs: list[Recommendation] = []
    names = [n for n in slopes if n in CONTROL_LIMITS]
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            authority = {}
            for n in (a, b):
                low, high = CONTROL_LIMITS[n]
                reach = max(baseline[n] - low, high - baseline[n])
                authority[n] = abs(slopes[n]) * reach
            total_authority = sum(authority.values())
            if total_authority < 1e-9:
                continue

            gap = target_logit - current_logit
            do: dict[str, float] = {}
            changes: dict[str, float] = {}
            effort = 0.0
            for n in (a, b):
                share = gap * authority[n] / total_authority
                low, high = CONTROL_LIMITS[n]
                proposed = float(np.clip(baseline[n] + share / slopes[n], low, high))
                do[n] = proposed
                changes[n] = proposed - baseline[n]
                effort += abs(changes[n]) / (high - low)

            prob_before, prob_after = fitted.effect_on_failure_probability(baseline, do)
            conf_a, expl_a = _path_confidence(fitted, a)
            conf_b, expl_b = _path_confidence(fitted, b)

            pairs.append(
                Recommendation(
                    levers=do,
                    changes=changes,
                    percent_changes={
                        n: 100.0 * changes[n] / baseline[n] if baseline[n] else float("nan")
                        for n in do
                    },
                    effort=effort,
                    prob_before=prob_before,
                    prob_after=prob_after,
                    feasible=prob_after <= target_probability + 1e-6,
                    confidence=min(conf_a, conf_b),
                    explanation=expl_a + expl_b,
                    note="; ".join(
                        n for n in [
                            "Two levers required; no single lever reaches the target.",
                            *(_extrapolation_note(k, v, observed_range) for k, v in do.items()),
                        ] if n
                    ),
                )
            )

    best_pairs = sorted(
        (p for p in pairs if p.feasible), key=lambda r: r.rank_key
    )
    if best_pairs:
        return best_pairs + sorted(results, key=lambda r: -r.risk_reduction)

    return sorted(results + pairs, key=lambda r: -r.risk_reduction)


def observed_ranges(frame, levers: list[str] | None = None) -> dict[str, tuple[float, float]]:
    """Min and max actually seen for each lever, to bound recommendations."""
    return {
        name: (float(frame[name].min()), float(frame[name].max()))
        for name in (levers or CONTROLLABLE)
        if name in frame.columns
    }


def rejected_variables(fitted, frame) -> list[dict]:
    """
    Variables a correlation-ranked system would act on, and why we refuse.

    This is the recommender's negative space, and it is the part that justifies
    the whole architecture. Reporting what the engine *declined* to recommend
    is as informative as the recommendation itself.
    """
    table = fitted.correlation_vs_causation(frame)
    rejected = table[~table["has_causal_path"]].copy()

    out = []
    for _, row in rejected.iterrows():
        name = row["variable"]
        descendant_of_outcome = name in fitted.model.descendants(fitted.outcome)
        reason = (
            f"downstream of {fitted.outcome}: it records the problem, it cannot cause it"
            if descendant_of_outcome
            else "shares causes with failure but has no path to it (confounded)"
        )
        out.append(
            {
                "variable": name,
                "correlation": float(row["correlation"]),
                "causal_effect": 0.0,
                "reason": reason,
            }
        )
    return sorted(out, key=lambda d: -abs(d["correlation"]))


if __name__ == "__main__":
    from .discover import bootstrap_confidence, discover
    from .ingest import discovery_frame, merge_events
    from .plant import simulate
    from .scm import fit, worst_window

    sensors, events = simulate()
    merged = merge_events(sensors, events)
    frame, _ = discovery_frame(merged)
    model = discover(frame)
    model.confidence = bootstrap_confidence(frame, n_boot=25)
    fitted = fit(frame, model)
    baseline = worst_window(merged, fitted)
    ranges = observed_ranges(merged)

    print(f"=== situation ===")
    print(f"  failure probability now: {fitted.effect_on_failure_probability(baseline, {})[0]:.1%}")
    for lever in CONTROLLABLE:
        print(f"  {lever:14s} {baseline[lever]:8.1f} {CONTROL_UNITS[lever]}")

    print(f"\n=== ranked interventions (target 10%) ===")
    for i, rec in enumerate(recommend(fitted, baseline, target_probability=0.10, observed_range=ranges)[:5], 1):
        flag = "OK " if rec.feasible else "-- "
        print(f"\n{flag}{i}. {rec.summary()}")
        print(f"      effort {rec.effort:.0%} of operating range, confidence {rec.confidence:.0%}")
        for line in rec.explanation[:2]:
            print(f"      via {line}")
        if rec.note:
            print(f"      note: {rec.note}")

    print(f"\n=== refused, despite strong correlation ===")
    for item in rejected_variables(fitted, frame):
        print(f"  {item['variable']:14s} r={item['correlation']:+.3f}  effect={item['causal_effect']:.3f}")
        print(f"                 {item['reason']}")
