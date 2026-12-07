"""
Ground-truth plant: a structural causal model (SCM) of a CNC milling machine.

This module is the *oracle*. It is the only place in CausalTwin that knows the
real causal structure. Everything downstream (discovery, intervention
estimation, recommendation) is forbidden from importing TRUE_EDGES except for
scoring and validation. That separation is what lets us make a falsifiable
claim: we can measure whether the engine recovered reality, instead of
asserting that it did.

Two non-causal traps are planted deliberately:

  power_draw   is caused by spindle_load and bearing_temp, both of which also
               drive failure. It therefore correlates strongly with failure but
               intervening on it changes nothing. (Classic confounding.)

  alarm_rate   is a *descendant* of failure_risk. It correlates almost
               perfectly. A feature-importance model will rank it first. Acting
               on it is meaningless.

A correlation-driven system recommends both. A causal system rejects both.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------
# Ground truth structure
# --------------------------------------------------------------------------

# Operator set-points. These are the only variables the plant will let you act
# on, which is also true of the real machine: nothing inside the spindle
# decides the feed rate.
CONTROLLABLE = ["coolant_flow", "feed_rate", "tool_age"]

# Physical ranges for the controllables, used by the recommender to stay inside
# what the machine can actually do.
CONTROL_LIMITS = {
    "coolant_flow": (6.0, 18.0),    # L/min
    "feed_rate": (55.0, 145.0),     # mm/min
    "tool_age": (0.0, 400.0),       # hours since last tool change
}

CONTROL_UNITS = {
    "coolant_flow": "L/min",
    "feed_rate": "mm/min",
    "tool_age": "h",
}

OUTCOME = "failure_risk"

# Exogenous variables have no parents inside the system.
EXOGENOUS = ["ambient_temp", "coolant_flow", "feed_rate", "tool_age"]

TRUE_EDGES = [
    ("feed_rate", "spindle_load"),
    ("tool_age", "spindle_load"),
    ("spindle_load", "bearing_temp"),
    ("ambient_temp", "bearing_temp"),
    ("coolant_flow", "bearing_temp"),
    ("spindle_load", "vibration"),
    ("tool_age", "vibration"),
    ("bearing_temp", "lubricant_visc"),
    ("spindle_load", "power_draw"),
    ("bearing_temp", "power_draw"),
    ("bearing_temp", "failure_risk"),
    ("vibration", "failure_risk"),
    ("lubricant_visc", "failure_risk"),
    ("failure_risk", "alarm_rate"),
]

# The two variables that correlate with failure but cannot cause it. Used only
# for reporting and tests, never by the discovery or estimation code.
TRAPS = ["power_draw", "alarm_rate"]

VARIABLES = [
    "ambient_temp",
    "coolant_flow",
    "feed_rate",
    "tool_age",
    "spindle_load",
    "bearing_temp",
    "vibration",
    "lubricant_visc",
    "power_draw",
    "failure_risk",
    "alarm_rate",
]

# Structural coefficients. Tuned so that bearing temperature lands in a
# plausible 45-80 C band and the baseline failure probability sits near 12%,
# with enough spread that some windows are genuinely dangerous.
COEF = {
    "spindle_load": {"intercept": 18.0, "feed_rate": 0.42, "tool_age": 0.035, "sd": 3.0},
    "bearing_temp": {
        "intercept": 34.0,
        "spindle_load": 0.38,
        "ambient_temp": 0.55,
        "coolant_flow": -1.10,
        "sd": 2.0,
    },
    "vibration": {"intercept": 0.90, "spindle_load": 0.022, "tool_age": 0.0045, "sd": 0.25},
    "lubricant_visc": {"intercept": 68.0, "bearing_temp": -0.52, "sd": 1.5},
    "power_draw": {"intercept": 4.20, "spindle_load": 0.085, "bearing_temp": 0.030, "sd": 0.40},
    "failure_risk": {
        "intercept": -8.40,
        "bearing_temp": 0.085,
        "vibration": 0.950,
        "lubricant_visc": -0.055,
        "sd": 0.40,
    },
    # alarm_rate is a log-linear count process driven by risk.
    "alarm_rate": {"intercept": 2.50, "failure_risk": 0.72},
}

FAILURE_RISK_IS_LOGIT = True  # failure_risk is on the logit scale


def failure_probability(risk: np.ndarray | float) -> np.ndarray | float:
    """Map the latent risk index onto a probability of failure in the window."""
    return 1.0 / (1.0 + np.exp(-np.asarray(risk, dtype=float)))


def _ar1(n: int, rho: float, sd: float, rng: np.random.Generator) -> np.ndarray:
    """First-order autoregressive series, used for slow ambient drift."""
    out = np.zeros(n)
    innovation = rng.normal(0.0, sd, size=n)
    for i in range(1, n):
        out[i] = rho * out[i - 1] + innovation[i]
    return out


def _piecewise_setpoint(
    n: int,
    levels: np.ndarray,
    mean_hold: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """
    Operator set-point: constant for a stretch, then changed to a new level.

    Real set-points are not redrawn every second. Holding them makes the data
    look like a plant log rather than a random number table, and it is what
    forces us to thin the sample before running independence tests.
    """
    out = np.empty(n)
    i = 0
    while i < n:
        hold = max(1, int(rng.exponential(mean_hold)))
        value = float(rng.choice(levels))
        out[i : i + hold] = value
        i += hold
    return out[:n]


def simulate(
    n_steps: int = 20000,
    seed: int = 7,
    interventions: dict[str, float] | None = None,
    freq_minutes: int = 5,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Run the plant and return (sensor time-series, event log).

    Parameters
    ----------
    interventions
        A do() operator. ``{"feed_rate": 88.0}`` means the feed rate is *set*
        to 88, overriding whatever the operator or the structural equation
        would have produced, and leaving every other equation intact.

    All exogenous noise is drawn up front from a single seeded generator and in
    a fixed order, so two runs with the same seed share identical noise. That
    makes a baseline run and an intervened run a *paired* comparison: the only
    difference between them is the intervention, so the measured effect is not
    swamped by sampling noise. The closed-loop validator depends on this.
    """
    do = dict(interventions or {})
    unknown = set(do) - set(VARIABLES)
    if unknown:
        raise ValueError(f"cannot intervene on unknown variables: {sorted(unknown)}")

    rng = np.random.default_rng(seed)

    # --- draw every noise source first, in a fixed order -------------------
    # Laplace rather than Gaussian: real sensor noise has heavier tails, and
    # non-Gaussianity is what makes edge *direction* identifiable from the data
    # alone (LiNGAM). Under Gaussian noise many orientations are statistically
    # indistinguishable and the engine would have to guess. Scale is set so the
    # standard deviation still equals COEF[...]["sd"].
    noise = {
        name: rng.laplace(0.0, COEF[name]["sd"] / np.sqrt(2.0), size=n_steps)
        for name in ["spindle_load", "bearing_temp", "vibration", "lubricant_visc", "power_draw", "failure_risk"]
    }
    ambient_drift = _ar1(n_steps, rho=0.95, sd=0.35, rng=rng)
    coolant_raw = _piecewise_setpoint(n_steps, np.array([8.0, 10.0, 12.0, 14.0, 16.0]), 30, rng)
    feed_raw = _piecewise_setpoint(n_steps, np.arange(60.0, 141.0, 10.0), 36, rng)
    tool_change_draws = rng.uniform(size=n_steps)
    failure_draw = rng.uniform(size=n_steps)

    # --- exogenous variables ------------------------------------------------
    step_hours = freq_minutes / 60.0
    time_of_day = np.arange(n_steps) * step_hours

    ambient = 28.0 + 3.5 * np.sin(2 * np.pi * time_of_day / 24.0) + ambient_drift

    # Tool age is a sawtooth: it climbs until a tool change resets it. Changes
    # become more likely as the tool ages, which is how a real shop behaves.
    tool_age = np.zeros(n_steps)
    tool_changes: list[int] = []
    age = 40.0
    for i in range(n_steps):
        hazard = 0.0007 + 0.0030 * max(0.0, age - 240.0) / 100.0
        if i > 0 and tool_change_draws[i] < hazard:
            age = 0.0
            tool_changes.append(i)
        tool_age[i] = age
        age = min(age + step_hours, CONTROL_LIMITS["tool_age"][1])

    values: dict[str, np.ndarray] = {
        "ambient_temp": ambient,
        "coolant_flow": coolant_raw,
        "feed_rate": feed_raw,
        "tool_age": tool_age,
    }

    # --- structural equations, in topological order -------------------------
    def apply_do(name: str, computed: np.ndarray) -> np.ndarray:
        if name in do:
            return np.full(n_steps, float(do[name]))
        return computed

    for name in EXOGENOUS:
        values[name] = apply_do(name, values[name])

    c = COEF["spindle_load"]
    values["spindle_load"] = apply_do(
        "spindle_load",
        c["intercept"]
        + c["feed_rate"] * values["feed_rate"]
        + c["tool_age"] * values["tool_age"]
        + noise["spindle_load"],
    )

    c = COEF["bearing_temp"]
    values["bearing_temp"] = apply_do(
        "bearing_temp",
        c["intercept"]
        + c["spindle_load"] * values["spindle_load"]
        + c["ambient_temp"] * values["ambient_temp"]
        + c["coolant_flow"] * values["coolant_flow"]
        + noise["bearing_temp"],
    )

    c = COEF["vibration"]
    values["vibration"] = apply_do(
        "vibration",
        c["intercept"]
        + c["spindle_load"] * values["spindle_load"]
        + c["tool_age"] * values["tool_age"]
        + noise["vibration"],
    )

    c = COEF["lubricant_visc"]
    values["lubricant_visc"] = apply_do(
        "lubricant_visc",
        c["intercept"] + c["bearing_temp"] * values["bearing_temp"] + noise["lubricant_visc"],
    )

    # Trap 1: a pure effect of two causes of failure. No path to failure_risk.
    c = COEF["power_draw"]
    values["power_draw"] = apply_do(
        "power_draw",
        c["intercept"]
        + c["spindle_load"] * values["spindle_load"]
        + c["bearing_temp"] * values["bearing_temp"]
        + noise["power_draw"],
    )

    c = COEF["failure_risk"]
    values["failure_risk"] = apply_do(
        "failure_risk",
        c["intercept"]
        + c["bearing_temp"] * values["bearing_temp"]
        + c["vibration"] * values["vibration"]
        + c["lubricant_visc"] * values["lubricant_visc"]
        + noise["failure_risk"],
    )

    prob_fail = failure_probability(values["failure_risk"])
    failure_event = (failure_draw < prob_fail).astype(int)

    # Trap 2: alarms are logged *because* risk is high. Strictly downstream.
    c = COEF["alarm_rate"]
    alarm_lambda = np.exp(c["intercept"] + c["failure_risk"] * values["failure_risk"])
    alarm_count = rng.poisson(np.clip(alarm_lambda, 0.0, 60.0))
    values["alarm_rate"] = apply_do("alarm_rate", alarm_count.astype(float))

    sensors = pd.DataFrame(
        {
            "timestamp": pd.date_range("2026-11-01", periods=n_steps, freq=f"{freq_minutes}min"),
            **{name: values[name] for name in VARIABLES if name != "alarm_rate"},
            "failure_prob_true": prob_fail,
            "failure_event": failure_event,
        }
    )

    # --- event log: discrete, timestamped, a different shape of data --------
    records: list[dict] = []
    for i in np.flatnonzero(alarm_count > 0):
        records.append(
            {
                "timestamp": sensors["timestamp"].iloc[i],
                "event_type": "ALARM",
                "detail": "vibration_threshold",
                "count": int(alarm_count[i]),
            }
        )
    for i in tool_changes:
        records.append(
            {
                "timestamp": sensors["timestamp"].iloc[i],
                "event_type": "MAINTENANCE",
                "detail": "tool_change",
                "count": 1,
            }
        )
    for i in np.flatnonzero(failure_event == 1):
        records.append(
            {
                "timestamp": sensors["timestamp"].iloc[i],
                "event_type": "FAILURE",
                "detail": "unplanned_stop",
                "count": 1,
            }
        )

    events = pd.DataFrame(records)
    if not events.empty:
        events = events.sort_values("timestamp").reset_index(drop=True)

    return sensors, events


def true_graph_edges() -> list[tuple[str, str]]:
    """Ground-truth edge list, for scoring only."""
    return list(TRUE_EDGES)


if __name__ == "__main__":
    sensors, events = simulate()

    print("=== sensor summary ===")
    print(sensors.drop(columns=["timestamp"]).describe().T[["mean", "std", "min", "max"]].round(2))

    print("\n=== event log ===")
    print(events["event_type"].value_counts())

    print(f"\nbaseline failure rate: {sensors['failure_event'].mean():.1%}")
    print(f"mean failure probability: {sensors['failure_prob_true'].mean():.1%}")

    print("\n=== correlation with failure_risk (the naive signal) ===")
    corr = (
        sensors.drop(columns=["timestamp", "failure_event", "failure_prob_true"])
        .corrwith(sensors["failure_risk"])
        .drop("failure_risk")
        .sort_values(key=abs, ascending=False)
    )
    print(corr.round(3))
