"""
Self-checks for CausalTwin. Run with: python3 tests/test_core.py

Plain asserts and a small runner rather than pytest, so the checks run with
nothing installed beyond what the engine already needs.

These are not smoke tests. Each one encodes a claim the project makes, and each
would fail if that claim stopped being true -- including one regression test
for a sign error that did occur during development.
"""

from __future__ import annotations

import sys
import traceback
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from causaltwin.ingest import ORACLE_ONLY, discovery_frame, merge_events
from causaltwin.pipeline import build
from causaltwin.plant import CONTROLLABLE, TRAPS, TRUE_EDGES, simulate
from causaltwin.recommend import recommend, rejected_variables
from causaltwin.validate import validate_intervention, validate_traps

CHECKS = []


def check(fn):
    CHECKS.append(fn)
    return fn


print("building the twin once for all checks ...", flush=True)
TWIN = build()
print(f"  {TWIN.ingest_report['effective_rows']} rows, "
      f"{len(TWIN.model.edges)} edges discovered\n", flush=True)


# ----------------------------------------------------------------------
# the plant itself
# ----------------------------------------------------------------------

@check
def paired_runs_share_noise():
    """
    Same seed must give identical noise, or the validator is measuring noise.

    The closed loop compares a baseline run against an intervened run. If the
    two did not share their exogenous draws, the difference between them would
    include sampling variation and the measured 'effect' would be partly
    fiction.
    """
    a, _ = simulate(n_steps=400, seed=5)
    b, _ = simulate(n_steps=400, seed=5)
    assert a["failure_risk"].equals(b["failure_risk"]), "identical seeds diverged"

    c, _ = simulate(n_steps=400, seed=6)
    assert not a["failure_risk"].equals(c["failure_risk"]), "different seeds matched"


@check
def intervening_downstream_cannot_move_the_outcome():
    """
    In the true plant, forcing a trap variable must leave failure untouched.

    This is the ground truth the whole project rests on. power_draw is a meter
    reading and alarm_rate is a log entry; neither is upstream of anything.
    """
    base, _ = simulate(n_steps=2000, seed=5)
    for trap in TRAPS:
        forced, _ = simulate(n_steps=2000, seed=5, interventions={trap: 99.0})
        delta = abs(forced["failure_prob_true"].mean() - base["failure_prob_true"].mean())
        assert delta < 1e-9, f"do({trap}) moved failure probability by {delta}"


@check
def intervening_upstream_does_move_the_outcome():
    """The counterpart: real levers must actually do something, or nothing is testable."""
    base, _ = simulate(n_steps=2000, seed=5)
    forced, _ = simulate(n_steps=2000, seed=5, interventions={"coolant_flow": 17.0})
    delta = base["failure_prob_true"].mean() - forced["failure_prob_true"].mean()
    assert delta > 0.01, f"flooding coolant changed failure probability by only {delta:.4f}"


# ----------------------------------------------------------------------
# the oracle boundary
# ----------------------------------------------------------------------

@check
def oracle_columns_never_reach_the_engine():
    """
    failure_prob_true and failure_event must not appear in the analysis frame.

    Either one would leak the answer: the first is the simulator's internal
    probability, the second a draw from it. A graph learned with them present
    would be worthless and would look excellent.
    """
    sensors, events = simulate(n_steps=3000, seed=5)
    frame, report = discovery_frame(merge_events(sensors, events))
    for leaked in ORACLE_ONLY:
        assert leaked not in frame.columns, f"{leaked} leaked into discovery"
        assert leaked not in report["columns"], f"{leaked} leaked into the report"


# ----------------------------------------------------------------------
# discovery
# ----------------------------------------------------------------------

@check
def discovery_recovers_the_graph():
    """Precision must be perfect and recall high, with no reversed edges."""
    r = TWIN.recovery
    assert r["precision"] >= 0.95, f"precision {r['precision']:.2f} -- spurious edges appeared"
    assert r["recall"] >= 0.70, f"recall {r['recall']:.2f} -- too many edges missed"
    assert not r["reversed"], f"reversed edges: {r['reversed']}"
    assert r["shd"] <= 3, f"SHD {r['shd']} is worse than expected"


@check
def traps_have_no_discovered_path_to_failure():
    """
    The load-bearing claim. If either trap gains a path to the outcome, the
    engine starts recommending that an operator act on a meter reading.
    """
    for trap in TRAPS:
        assert not TWIN.model.has_path(trap, TWIN.fitted.outcome), (
            f"{trap} acquired a causal path to failure"
        )


@check
def bootstrap_separates_solid_edges_from_shaky_ones():
    """Confidence must discriminate: true edges stable, near-misses not."""
    confidence = TWIN.model.confidence
    assert confidence, "no bootstrap confidence computed"

    true_set = set(TRUE_EDGES)
    real = [c for e, c in confidence.items() if e in true_set]
    noise = [c for e, c in confidence.items() if e not in true_set]

    assert np.mean(real) > 0.8, f"true edges averaged only {np.mean(real):.2f}"
    if noise:
        assert np.mean(noise) < 0.5, f"spurious edges averaged {np.mean(noise):.2f}"


# ----------------------------------------------------------------------
# the do() operator
# ----------------------------------------------------------------------

@check
def do_on_a_leaf_leaves_its_ancestors_alone():
    """
    Intervening must cut a variable off from its parents, not propagate back.

    Getting this wrong is the classic do() implementation bug: setting a
    variable and then letting its parent equation overwrite it, or letting the
    change flow upstream.
    """
    fitted, baseline = TWIN.fitted, TWIN.baseline
    before = fitted.propagate(baseline)
    after = fitted.propagate(baseline, {"power_draw": 40.0})

    assert abs(after["power_draw"] - 40.0) < 1e-9, "do() did not take effect"
    for ancestor in TWIN.model.ancestors("power_draw"):
        assert abs(after[ancestor] - before[ancestor]) < 1e-9, (
            f"do(power_draw) changed its ancestor {ancestor}"
        )


@check
def nudge_measures_from_the_propagated_baseline():
    """
    Regression test for a real sign error.

    An earlier version offset a variable from its *observed* value while
    comparing against its *propagated* value. For any variable with parents the
    two differ by that window's residual, so the residual was being reported as
    part of the intervention's effect -- which flipped the sign on
    lubricant_visc, a weak lever. The effect of moving a variable must equal its
    path coefficient times the step, exactly.
    """
    fitted = TWIN.fitted
    risk = fitted.equations["failure_risk"].coef
    visc = fitted.equations["lubricant_visc"].coef

    expected = risk["lubricant_visc"]
    measured = fitted.effect(TWIN.baseline, fitted.nudge(TWIN.baseline, "lubricant_visc", 1.0))
    assert abs(measured - expected) < 1e-9, f"expected {expected:+.5f}, measured {measured:+.5f}"
    assert measured < 0, "higher lubricant viscosity must reduce risk, not raise it"

    # bearing_temp acts through two paths; both must be counted
    expected_bt = risk["bearing_temp"] + visc["bearing_temp"] * risk["lubricant_visc"]
    measured_bt = fitted.effect(TWIN.baseline, fitted.nudge(TWIN.baseline, "bearing_temp", 1.0))
    assert abs(measured_bt - expected_bt) < 1e-9, "multi-path effect miscounted"


@check
def correlation_and_causation_actually_disagree():
    """
    The project's whole premise, asserted.

    Each trap must correlate strongly with failure and have exactly zero
    estimated effect. If this ever stops holding, the demo is making a point
    the data no longer supports.
    """
    table = TWIN.fitted.correlation_vs_causation(TWIN.frame, TWIN.baseline)
    for trap in TRAPS:
        row = table[table["variable"] == trap].iloc[0]
        assert abs(row["correlation"]) > 0.5, f"{trap} correlation only {row['correlation']:.2f}"
        assert abs(row["causal_effect_per_sd"]) < 1e-9, f"{trap} was given a nonzero effect"

    rejected = {d["variable"] for d in rejected_variables(TWIN.fitted, TWIN.frame)}
    assert set(TRAPS) <= rejected, f"traps missing from the refusal list: {set(TRAPS) - rejected}"


# ----------------------------------------------------------------------
# recommendation and closed loop
# ----------------------------------------------------------------------

@check
def recommender_proposes_only_real_levers():
    """Recommendations must name set-points, never meter readings."""
    recs = recommend(TWIN.fitted, TWIN.baseline, 0.10, observed_range=TWIN.ranges)
    assert recs, "no recommendations produced"
    for rec in recs:
        for lever in rec.levers:
            assert lever in CONTROLLABLE, f"proposed acting on {lever}, which is not a set-point"


@check
def recommendation_works_on_the_true_plant():
    """
    The closed loop. The engine's top recommendation must move the real plant
    in the direction claimed, by an amount in the right ballpark.

    The tolerance is deliberately loose on magnitude and strict on direction.
    Two edges are known to be missing from the learned graph, so effect sizes
    are understated; a recommendation that pointed the wrong way would be a
    different and much worse kind of failure.
    """
    best = recommend(TWIN.fitted, TWIN.baseline, 0.10, observed_range=TWIN.ranges)[0]
    result = validate_intervention(
        TWIN.fitted, TWIN.merged, best.levers, n_rows=60, n_steps=6000
    )
    assert result.actual_delta < 0, (
        f"recommended intervention made the plant worse: {result.actual_delta:+.3f}"
    )
    assert result.direction_correct, "predicted and actual effects disagree in sign"
    assert result.absolute_error < 0.05, f"absolute error {result.absolute_error:.3f} too large"


@check
def refusals_hold_up_on_the_true_plant():
    """
    The decisive check: the variables the engine refused to act on must, when
    forced onto the real plant, do nothing.
    """
    for result in validate_traps(TWIN.fitted, TWIN.merged, n_steps=6000):
        assert abs(result.actual_delta) < 0.005, (
            f"{result.intervention} actually changed failure probability by "
            f"{result.actual_delta:+.4f}"
        )
        assert abs(result.predicted_delta) < 0.01, "engine predicted an effect it should not"


# ----------------------------------------------------------------------

def main() -> int:
    passed, failed = 0, []
    for fn in CHECKS:
        name = fn.__name__
        try:
            fn()
        except AssertionError as exc:
            failed.append((name, str(exc)))
            print(f"FAIL  {name}\n        {exc}")
        except Exception:
            failed.append((name, "error"))
            print(f"ERROR {name}")
            traceback.print_exc()
        else:
            passed += 1
            print(f"ok    {name}")

    print(f"\n{passed}/{len(CHECKS)} checks passed")
    if failed:
        print("\nfailures:")
        for name, msg in failed:
            print(f"  {name}: {msg}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
