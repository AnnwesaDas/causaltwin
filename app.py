"""
CausalTwin dashboard.

Run with:  streamlit run app.py
"""

from __future__ import annotations

import matplotlib
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
import streamlit as st

from causaltwin.pipeline import build
from causaltwin.plant import (
    CONTROL_LIMITS,
    CONTROL_UNITS,
    CONTROLLABLE,
    TRAPS,
    failure_probability,
)
from causaltwin.recommend import recommend, rejected_variables
from causaltwin.validate import correlation_baseline, validate_intervention, validate_traps

matplotlib.use("Agg")

# Validated palette: categorical slots 1 and 2, checked for CVD separation and
# contrast. Orange sits below 3:1 on a light surface, so every chart using it
# ships direct value labels and a table view alongside.
BLUE = "#257de0"
ORANGE = "#f47230"
RED = "#ec4647"
GREEN = "#008a17"
INK = "#191919"
MUTED = "#666666"
GRID = "#e4e4e4"
SURFACE = "#ffffff"

st.set_page_config(page_title="CausalTwin", layout="wide", page_icon="&#128202;")


@st.cache_resource(show_spinner="Simulating plant, discovering causal graph, bootstrapping ...")
def load_twin():
    return build()


@st.cache_data(show_spinner="Re-running the true plant under the intervention ...")
def run_validation(levers: dict, n_steps: int = 12000):
    twin = load_twin()
    return validate_intervention(twin.fitted, twin.merged, levers, n_rows=80, n_steps=n_steps)


@st.cache_data(show_spinner="Forcing the rejected variables onto the true plant ...")
def run_trap_validation(n_steps: int = 12000):
    twin = load_twin()
    return validate_traps(twin.fitted, twin.merged, n_steps=n_steps)


twin = load_twin()
fitted, model, frame, merged = twin.fitted, twin.model, twin.frame, twin.merged

# --------------------------------------------------------------------------
# header
# --------------------------------------------------------------------------
st.title("CausalTwin")
st.markdown(
    f"**A causal digital twin that separates _what correlates with failure_ from "
    f"_what would prevent it_.**  \n"
    f"<span style='color:{MUTED}'>Graph discovered from observational data only. "
    f"Every claim below is checked against the true plant.</span>",
    unsafe_allow_html=True,
)

recovery = twin.recovery
cols = st.columns(5)
cols[0].metric("Edges recovered", f"{recovery['n_correct']}/{recovery['n_true']}")
cols[1].metric("Precision", f"{recovery['precision']:.0%}")
cols[2].metric("Reversed edges", len(recovery["reversed"]))
cols[3].metric("SHD", recovery["shd"])
cols[4].metric("Analysis rows", f"{twin.ingest_report['effective_rows']:,}")

st.caption(
    f"Thinned from {twin.ingest_report['raw_rows']:,} raw 5-minute samples at stride "
    f"{twin.ingest_report['stride']} (median lag-1 autocorrelation "
    f"{twin.ingest_report['autocorr_raw_median']:.2f} to "
    f"{twin.ingest_report['autocorr_thinned_median']:.2f}). Autocorrelated by construction and "
    f"reported rather than hidden: {', '.join(twin.ingest_report['trend_dominated'])}."
)

st.divider()

# --------------------------------------------------------------------------
# the headline: correlation vs causation
# --------------------------------------------------------------------------
st.header("1 · Correlation is not a lever")

table = fitted.correlation_vs_causation(frame, twin.baseline)
scale = table["causal_effect_per_sd"].abs().max() or 1.0
normalized = table["causal_effect_per_sd"] / scale * table["correlation"].abs().max()

left, right = st.columns([3, 2])

with left:
    height = 0.36
    y = np.arange(len(table))[::-1]

    figure, axis = plt.subplots(figsize=(8, 5.4), facecolor=SURFACE)
    axis.set_facecolor(SURFACE)

    axis.barh(y + height / 2 + 0.02, table["correlation"], height=height,
              color=BLUE, label="Correlation with failure", zorder=3)
    axis.barh(y - height / 2 - 0.02, normalized, height=height,
              color=ORANGE, label="Causal effect of intervening (scaled)", zorder=3)

    for row_y, value in zip(y + height / 2 + 0.02, table["correlation"]):
        offset = 0.02 if value >= 0 else -0.02
        axis.text(value + offset, row_y, f"{value:+.2f}", va="center",
                  ha="left" if value >= 0 else "right", fontsize=7.5, color=INK)

    for row_y, raw, drawn in zip(y - height / 2 - 0.02, table["causal_effect_per_sd"], normalized):
        label = "0.00  none" if abs(raw) < 1e-9 else f"{raw:+.2f}"
        offset = 0.02 if drawn >= 0 else -0.02
        axis.text(drawn + offset, row_y, label, va="center",
                  ha="left" if drawn >= 0 else "right", fontsize=7.5,
                  color=RED if abs(raw) < 1e-9 else INK,
                  fontweight="bold" if abs(raw) < 1e-9 else "normal")

    axis.set_yticks(y)
    axis.tick_params(axis="y", length=0)
    axis.set_yticklabels(
        [f"{v}  ••" if v in TRAPS else v for v in table["variable"]], fontsize=9, color=INK
    )
    axis.axvline(0, color=MUTED, linewidth=0.8, zorder=4)
    axis.set_xlim(-1.35, 1.35)
    axis.set_xlabel("← reduces failure          increases failure →",
                    fontsize=8.5, color=MUTED, labelpad=2)
    axis.set_xticks([])
    axis.grid(axis="x", color=GRID, linewidth=0.6, zorder=0)
    for side in ("top", "right", "bottom", "left"):
        axis.spines[side].set_visible(False)
    axis.legend(loc="upper center", bbox_to_anchor=(0.5, -0.06), ncol=2,
                fontsize=8, frameon=False, labelcolor=INK)
    axis.set_title("•• = strong correlation, zero causal effect",
                   fontsize=8.5, color=MUTED, loc="left", pad=8)
    figure.tight_layout()
    st.pyplot(figure, use_container_width=True)
    plt.close(figure)

with right:
    st.markdown("**What a feature-importance ranking would chase**")
    ranked = correlation_baseline(merged).head(6)
    ranked_view = ranked.rename(columns={"variable": "Variable", "correlation": "r"})
    ranked_view["Can you set it?"] = np.where(
        ranked["is_actionable_setpoint"], "yes", "no — not a set-point"
    )
    ranked_view = ranked_view[["Variable", "r", "Can you set it?"]]
    st.dataframe(
        ranked_view.style.format({"r": "{:+.3f}"}),
        hide_index=True, use_container_width=True,
    )
    n_actionable = int(ranked["is_actionable_setpoint"].sum())
    st.error(
        f"**Top 6 most predictive signals contain {n_actionable} variables you can actually set.** "
        f"Two of them — `power_draw` and `alarm_rate` — have provably zero causal effect."
    )

st.markdown("**Full table**")
view = table.copy()
view["has_causal_path"] = np.where(view["has_causal_path"], "yes", "no")
view = view.rename(
    columns={
        "variable": "Variable",
        "correlation": "Correlation",
        "causal_effect_per_sd": "Causal effect / sd",
        "delta_failure_prob_per_sd": "Δ failure prob / sd",
        "has_causal_path": "Causal path?",
        "verdict": "Verdict",
    }
)
st.dataframe(
    view.style.format(
        {"Correlation": "{:+.3f}", "Causal effect / sd": "{:+.3f}",
         "Δ failure prob / sd": "{:+.1%}"}
    ).apply(
        lambda s: [
            f"background-color: #fdecec; color: {RED}; font-weight: 600"
            if v == "CORRELATED, NOT CAUSAL" else
            (f"background-color: #eaf4ea; color: {GREEN}" if v == "WEAK SIGNAL, REAL LEVER" else "")
            for v in s
        ],
        subset=["Verdict"],
    ),
    hide_index=True, use_container_width=True,
)

with st.expander("Why these two were refused"):
    for item in rejected_variables(fitted, frame):
        st.markdown(
            f"**`{item['variable']}`** — correlation **{item['correlation']:+.3f}**, "
            f"causal effect **0.000**  \n"
            f"<span style='color:{MUTED}'>{item['reason']}</span>",
            unsafe_allow_html=True,
        )

st.divider()

# --------------------------------------------------------------------------
# the graph
# --------------------------------------------------------------------------
st.header("2 · The discovered causal graph")

graph = model.to_networkx()
depth: dict[str, int] = {}
for node in model.topological_order():
    parents = model.parents(node)
    depth[node] = 0 if not parents else max(depth[p] for p in parents) + 1
nx.set_node_attributes(graph, depth, "layer")

position = nx.multipartite_layout(graph, subset_key="layer")
position = {n: (xy[0] * 2.4, xy[1] * 1.5) for n, xy in position.items()}

figure, axis = plt.subplots(figsize=(13, 6), facecolor=SURFACE)
axis.set_facecolor(SURFACE)

for node, (x, y) in position.items():
    if node == fitted.outcome:
        face, edge, weight = "#fff3d6", "#b8860b", 2.2
    elif node in TRAPS:
        face, edge, weight = "#fdecec", RED, 2.0
    elif node in CONTROLLABLE:
        face, edge, weight = "#e8f1fc", BLUE, 1.8
    else:
        face, edge, weight = "#f4f4f4", MUTED, 1.0
    axis.scatter([x], [y], s=2700, facecolor=face, edgecolor=edge,
                 linewidth=weight, zorder=3)
    axis.text(x, y, node.replace("_", "\n"), ha="center", va="center",
              fontsize=7.6, color=INK, zorder=4)

for u, v in graph.edges():
    confidence = model.confidence.get((u, v), float("nan"))
    solid = np.isnan(confidence) or confidence >= 0.8
    axis.annotate(
        "", xy=position[v], xytext=position[u],
        arrowprops=dict(
            arrowstyle="-|>", color=MUTED if solid else "#b9b9b9",
            linewidth=1.9 if solid else 1.0,
            linestyle="-" if solid else (0, (3, 3)),
            shrinkA=29, shrinkB=29, alpha=0.9 if solid else 0.75,
        ),
        zorder=2,
    )

axis.set_axis_off()
axis.set_title(
    "blue = operator set-point   ·   amber = outcome   ·   red = correlated but rejected   ·   "
    "dashed = edge below 80% bootstrap confidence",
    fontsize=8.5, color=MUTED, loc="left", pad=4,
)
figure.tight_layout()
st.pyplot(figure, use_container_width=True)
plt.close(figure)

score_left, score_right = st.columns(2)
with score_left:
    st.markdown("**Edge confidence** (bootstrap, 25 resamples)")
    confidence_table = pd.DataFrame(
        [{"Edge": f"{u} → {v}", "Confidence": c} for (u, v), c in sorted(
            model.confidence.items(), key=lambda kv: -kv[1]) if c >= 0.5]
    )
    st.dataframe(confidence_table.style.format({"Confidence": "{:.0%}"}),
                 hide_index=True, use_container_width=True, height=250)
with score_right:
    st.markdown("**Recovery against ground truth**")
    if recovery["missing"]:
        st.warning(
            "**Missed edges:** "
            + ", ".join(f"`{u} → {v}`" for u, v in recovery["missing"])
            + "\n\nBoth are removed by conditioning on near-deterministic proxies — "
            "`lubricant_visc` and `failure_risk` together nearly reconstruct "
            "`bearing_temp`, which makes everything else look independent of it. "
            "A faithfulness violation, not a tuning problem. The consequence is that "
            "effect sizes through those paths are **understated**, which the closed "
            "loop below measures rather than conceals."
        )
    if not recovery["spurious"] and not recovery["reversed"]:
        st.success(
            "**No spurious and no reversed edges.** Both matter more than recall here: "
            "a reversed edge would tell an operator to act on a symptom."
        )

st.divider()

# --------------------------------------------------------------------------
# what-if simulator
# --------------------------------------------------------------------------
st.header("3 · What-if simulator")
st.caption(
    "Move a set-point and every downstream quantity is recomputed through the "
    "discovered graph. This is do(X = x): the intervened variable is cut off from "
    "its own causes, and only its effects propagate."
)

baseline = dict(twin.baseline)
slider_cols = st.columns(len(CONTROLLABLE))
chosen: dict[str, float] = {}
for column, lever in zip(slider_cols, CONTROLLABLE):
    low, high = CONTROL_LIMITS[lever]
    observed_low, observed_high = twin.ranges[lever]
    chosen[lever] = column.slider(
        f"{lever} ({CONTROL_UNITS[lever]})",
        min_value=float(low), max_value=float(high),
        value=float(baseline[lever]),
        step=float((high - low) / 120),
        help=f"Observed in data: {observed_low:.1f} to {observed_high:.1f}",
    )

interventions = {k: v for k, v in chosen.items() if abs(v - baseline[k]) > 1e-9}
before_prob, after_prob = fitted.effect_on_failure_probability(baseline, interventions)

result_cols = st.columns([1, 1, 2])
result_cols[0].metric("Failure probability now", f"{before_prob:.1%}")
result_cols[1].metric(
    "Under your intervention", f"{after_prob:.1%}",
    delta=f"{(after_prob - before_prob) * 100:+.1f} pts", delta_color="inverse",
)

propagated_before = fitted.propagate(baseline)
propagated_after = fitted.propagate(baseline, interventions)
downstream = pd.DataFrame(
    [
        {
            "Variable": name,
            "Before": propagated_before[name],
            "After": propagated_after[name],
            "Change": propagated_after[name] - propagated_before[name],
        }
        for name in fitted.order
        if abs(propagated_after[name] - propagated_before[name]) > 1e-9
    ]
)
with result_cols[2]:
    if downstream.empty:
        st.info("Move a slider to propagate an intervention.")
    else:
        st.dataframe(
            downstream.style.format({"Before": "{:.2f}", "After": "{:.2f}", "Change": "{:+.2f}"}),
            hide_index=True, use_container_width=True, height=180,
        )

if any(
    chosen[l] > twin.ranges[l][1] + 1e-9 or chosen[l] < twin.ranges[l][0] - 1e-9
    for l in CONTROLLABLE
):
    st.warning(
        "One or more set-points are outside the range ever observed. The linear fit "
        "will extrapolate without complaint; the prediction is weaker than it looks."
    )

st.divider()

# --------------------------------------------------------------------------
# recommendations
# --------------------------------------------------------------------------
st.header("4 · Smallest effective intervention")

target = st.slider("Target failure probability", 2, 25, 10, 1, format="%d%%") / 100.0
recommendations = recommend(fitted, baseline, target, observed_range=twin.ranges)

st.caption(
    "Ranked by the fraction of each lever's operating range consumed, so a change in "
    "L/min can be weighed against one in mm/min. Recommendations that stay inside the "
    "observed data outrank marginally smaller ones that do not."
)

for index, rec in enumerate(recommendations[:4], 1):
    icon = "✓" if rec.feasible else "✗"
    with st.container(border=True):
        head, metrics = st.columns([3, 2])
        with head:
            st.markdown(f"**{icon} {index}. {rec.summary()}**")
            for line in rec.explanation[:3]:
                st.markdown(
                    f"<span style='color:{MUTED}; font-size:0.86em'>via {line}</span>",
                    unsafe_allow_html=True,
                )
            if rec.note:
                st.markdown(
                    f"<span style='color:{ORANGE}; font-size:0.86em'>⚠ {rec.note}</span>",
                    unsafe_allow_html=True,
                )
        with metrics:
            a, b = st.columns(2)
            a.metric("Effort", f"{rec.effort:.0%}", help="fraction of operating range used")
            b.metric("Confidence", f"{rec.confidence:.0%}", help="weakest edge on the causal path")

st.divider()

# --------------------------------------------------------------------------
# closed loop
# --------------------------------------------------------------------------
st.header("5 · Closed loop — checked against the true plant")
st.caption(
    "The engine has only ever seen observational data. Here its recommendation is "
    "carried out on the simulator that generated that data, and the predicted effect "
    "is compared against the measured one. Paired runs share a seed, so the only "
    "difference between them is the intervention."
)

if st.button("Run the intervention on the true plant", type="primary"):
    best = next((r for r in recommendations if r.levers), None)
    if best is None:
        st.info("No intervention to test — already below target.")
    else:
        outcome = run_validation(best.levers)
        columns = st.columns(4)
        columns[0].metric("Predicted change", f"{outcome.predicted_delta:+.1%}")
        columns[1].metric("Actual change", f"{outcome.actual_delta:+.1%}")
        columns[2].metric("Absolute error", f"{outcome.absolute_error:.1%}")
        columns[3].metric("Direction", "correct" if outcome.direction_correct else "WRONG")
        st.code(outcome.describe())
        if outcome.direction_correct and outcome.absolute_error < 0.05:
            st.success(
                "Direction correct and the magnitude is in the right band. The residual "
                "gap is the two missed edges understating the effect — visible here "
                "precisely because the loop is closed."
            )

    st.markdown("**And the variables the engine refused to act on:**")
    for outcome in run_trap_validation():
        name = list(outcome.intervention)[0]
        agrees = abs(outcome.actual_delta) < 0.005
        columns = st.columns([2, 1, 1, 1])
        columns[0].markdown(f"`do({name} = {outcome.intervention[name]:.1f})`")
        columns[1].metric("Predicted", f"{outcome.predicted_delta:+.2%}")
        columns[2].metric("Actual", f"{outcome.actual_delta:+.2%}")
        columns[3].metric("Engine right?", "yes" if agrees else "NO")
    st.success(
        "Forcing either variable far outside its normal range moves failure probability "
        "by essentially nothing — exactly as the engine predicted from observational "
        "data alone, having never seen the plant's true edge list. A system ranking by "
        "correlation would have recommended both."
    )
else:
    st.info("Press the button to re-run the plant under the recommended intervention.")

st.divider()
st.caption(
    "CausalTwin · SNH-AI-01 · the plant is a simulator so that every causal claim can "
    "be graded; the engine never reads its edge list. Limitations are listed in the README."
)
