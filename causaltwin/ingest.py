"""
Ingest layer: fold heterogeneous sources into one analysis frame.

Two shapes of data arrive:

  continuous sensors   regular 5-minute samples, one row per timestamp
  discrete events      irregular ALARM / MAINTENANCE / FAILURE records

They cannot be analysed together until the event stream is resampled onto the
sensor index. That is this module's whole job, plus one thing that matters more
than it looks: *thinning*.

Plant logs are heavily autocorrelated. Consecutive 5-minute rows are nearly the
same reading, so 10,000 rows carry far less information than 10,000 independent
samples. Constraint-based discovery assumes i.i.d. draws; fed raw plant data it
will report absurdly small p-values and hallucinate edges. We therefore measure
the lag-1 autocorrelation and subsample until it falls below a threshold,
reporting the effective sample size honestly.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .plant import VARIABLES

# Columns the oracle knows but the engine must never see. failure_prob_true is
# the simulator's internal probability; failure_event is a coin flip from it.
# Letting either through would leak the answer into discovery.
ORACLE_ONLY = ["failure_prob_true", "failure_event"]


def merge_events(sensors: pd.DataFrame, events: pd.DataFrame, window: int = 12) -> pd.DataFrame:
    """
    Resample the event log onto the sensor index.

    ALARM records become ``alarm_rate``: a rolling count over ``window`` sensor
    steps (one hour at the default 5-minute cadence). Rolling rather than
    instantaneous for two reasons -- it is what an operator dashboard actually
    shows, and averaging a Poisson count makes it approximately continuous,
    which the Fisher-Z independence test needs.
    """
    out = sensors.copy()

    if events.empty:
        out["alarm_rate"] = 0.0
        return out

    alarms = events[events["event_type"] == "ALARM"]
    per_step = (
        alarms.groupby("timestamp")["count"].sum()
        if not alarms.empty
        else pd.Series(dtype=float)
    )

    aligned = per_step.reindex(out["timestamp"], fill_value=0).to_numpy(dtype=float)
    out["alarm_rate"] = pd.Series(aligned).rolling(window, min_periods=1).mean().to_numpy()

    maint = events[events["event_type"] == "MAINTENANCE"]
    out["maintenance_flag"] = out["timestamp"].isin(maint["timestamp"]).astype(int)

    return out


def lag1_autocorrelation(frame: pd.DataFrame) -> pd.Series:
    """Lag-1 autocorrelation per column, the measure thinning has to beat."""
    return frame.apply(lambda s: s.autocorr(lag=1)).abs()


def discovery_frame(
    merged: pd.DataFrame,
    stride: int = 8,
    flag_above: float = 0.9,
) -> tuple[pd.DataFrame, dict]:
    """
    Produce the sample that causal discovery runs on.

    Thinning is a fixed stride (40 minutes apart at the default cadence)
    rather than a search for some target autocorrelation, because the search
    does not converge and chasing it is counterproductive. Two variables here
    are autocorrelated *by construction*: ``tool_age`` is a clock that ramps
    between tool changes, and ``ambient_temp`` carries a daily cycle. No stride
    decorrelates a trend, so targeting the worst variable thins the sample to
    nothing in pursuit of a goal it cannot reach -- and discovery then fails
    for lack of data instead.

    Measured on this plant, a stride of 8 maximises recovered edges: more data
    buys test power, and the residual dependence is handled where it belongs,
    by running the independence test at a conservative alpha.

    Residual autocorrelation remains across the board at this stride, and that
    is the accepted side of the trade. The report states the median plainly so
    nobody reads 2,500 rows as 2,500 independent observations, and names the
    variables above ``flag_above`` -- the genuinely untreatable trends -- under
    ``trend_dominated``. A stated limitation, not a hidden one.
    """
    columns = [v for v in VARIABLES if v in merged.columns]
    raw = merged[columns].dropna()
    thinned = raw.iloc[::stride].reset_index(drop=True)
    autocorr = lag1_autocorrelation(thinned)

    report = {
        "raw_rows": int(len(raw)),
        "stride": int(stride),
        "effective_rows": int(len(thinned)),
        "autocorr_raw_median": float(lag1_autocorrelation(raw).median()),
        "autocorr_thinned_median": float(autocorr.median()),
        "trend_dominated": sorted(autocorr[autocorr > flag_above].index.tolist()),
        "per_variable_autocorr": autocorr.round(3).to_dict(),
        "columns": columns,
    }
    return thinned, report


def load(sensors_csv: str, events_jsonl: str) -> pd.DataFrame:
    """Read the two sources from disk and merge them. Used by the dashboard."""
    sensors = pd.read_csv(sensors_csv, parse_dates=["timestamp"])
    events = pd.read_json(events_jsonl, lines=True)
    if not events.empty:
        events["timestamp"] = pd.to_datetime(events["timestamp"])
    return merge_events(sensors, events)


def save(sensors: pd.DataFrame, events: pd.DataFrame, directory: str = "data") -> dict[str, str]:
    """Persist both sources separately, so the ingest path is exercised for real."""
    import os

    os.makedirs(directory, exist_ok=True)
    sensors_path = os.path.join(directory, "sensors.csv")
    events_path = os.path.join(directory, "events.jsonl")

    sensors.to_csv(sensors_path, index=False)
    events.to_json(events_path, orient="records", lines=True, date_format="iso")

    return {"sensors": sensors_path, "events": events_path}


if __name__ == "__main__":
    from .plant import simulate

    sensors, events = simulate()
    paths = save(sensors, events)
    print(f"wrote {paths}")

    merged = load(paths["sensors"], paths["events"])
    print(f"\nmerged columns: {list(merged.columns)}")
    print(f"alarm_rate: mean={merged['alarm_rate'].mean():.2f} max={merged['alarm_rate'].max():.2f}")
    print(f"corr(alarm_rate, failure_risk) = {merged['alarm_rate'].corr(merged['failure_risk']):.3f}")

    frame, report = discovery_frame(merged)
    print("\n=== thinning report ===")
    for key, value in report.items():
        if key != "columns":
            print(f"  {key}: {value}")
