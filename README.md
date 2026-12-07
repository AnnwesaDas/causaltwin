# CausalTwin

**SpectoV National Hackathon 2026 · SNH-AI-01 · Causal Digital Twin**

A causal digital twin for a CNC milling machine that separates *what correlates
with failure* from *what would actually prevent it* — and then proves the
difference by carrying out its own recommendations on the plant and measuring
what happens.

---

## The claim, in one table

The engine sees only observational plant logs. It never reads the true causal
structure. Here is what it concludes about the variables that best predict
failure:

| Variable | Correlation with failure | Causal effect of intervening | Verdict |
|---|---|---|---|
| `bearing_temp` | **+0.84** | +0.73 | causal lever |
| `lubricant_visc` | **−0.80** | −0.19 | causal lever |
| `power_draw` | **+0.78** | **0.00** | **correlated, not causal** |
| `spindle_load` | **+0.77** | +0.24 | causal lever |
| `alarm_rate` | **+0.73** | **0.00** | **correlated, not causal** |
| `feed_rate` | +0.67 | +0.22 | causal lever |
| `tool_age` | +0.39 | +0.31 | weak signal, real lever |
| `coolant_flow` | −0.38 | **−0.41** | weak signal, real lever |

Two things are going wrong at once for anyone ranking by correlation:

**`power_draw` and `alarm_rate` are impostors.** Both correlate above 0.72.
Neither can affect failure at all. `power_draw` is a meter reading driven by
spindle load and bearing temperature — the same two things that drive failure,
so it inherits their correlation without inheriting any influence. `alarm_rate`
is strictly *downstream* of failure risk: it is the log of the problem, not a
cause of it. A feature-importance readout puts both near the top of the list an
engineer is handed.

**`coolant_flow` is the opposite mistake.** It correlates at only −0.38, so a
predictive model files it under "weak signal" — yet its causal effect is the
larger number. It looks unimportant precisely because the plant already uses it
well.

Correlation gets the ranking wrong in both directions. That is the problem this
project exists to fix.

---

## Why you can believe it

Most causal-inference demos assert that their graph is the true one, because on
real data nobody can check. Here the plant is a simulator with a known
structural causal model, so every claim is gradeable — and the engine is walled
off from that model. `plant.py` is the only module that knows the real edge
list; it is imported for *scoring and validation only*, never by discovery or
estimation.

That buys three things no amount of plausible output can:

### 1. The graph is scored, not asserted

```
edges exactly correct   12/14
precision               100%
recall                   86%
spurious edges             0
reversed edges             0
structural Hamming (SHD)   2
```

Precision and zero reversals matter more here than recall. A spurious or
backwards edge is what makes a system tell an operator to act on a symptom; a
missing edge only makes it under-claim.

### 2. Recommendations are carried out on the real plant

The engine recommends an intervention from observational data alone. We then
re-run the true plant with that `do()` applied and measure:

```
do(tool_age = 30.3)
    predicted    8.9% ->   6.8%  (-2.1%)
    actual       9.5% ->   6.2%  (-3.3%)
    error      1.2% absolute, 37% of the true effect, direction correct
```

Baseline and intervened runs share a random seed, so they see identical
exogenous noise and the difference between them is the intervention and nothing
else.

The direction is right and the magnitude is the right order, but the effect is
**understated by 37%** — and that number is not an embarrassment to hide, it is
the deliverable. The engine missed `tool_age → spindle_load`, so it only sees
one of the two paths by which a worn tool raises risk. A system that reports
its own 37% is more useful than one that reports a confident number it never
checked. This is the only part of the project that can fail, which is why it is
here.

### 3. The refusals are tested too — this is the decisive one

The engine declined to act on `power_draw` and `alarm_rate`. So we force those
interventions onto the true plant, pushing each far outside its normal range:

```
do(power_draw = 20.9)     predicted +0.0%    actual +0.0%
do(alarm_rate = 14.5)     predicted +0.1%    actual +0.0%
```

Nothing happens — exactly as predicted, by a system that inferred this from
correlational data without ever being told. A correlation-ranked system would
have bet on both.

---

## How it works

```
   plant.py          ground-truth SCM: 11 variables, 14 edges, two planted traps
       |             emits continuous sensors + a discrete event log
       v
   ingest.py         merge the two sources, resample events onto the sensor index,
       |             thin for autocorrelation, report the honest sample size
       v
   discover.py       PC decides WHICH edges exist (conditional independence)
       |             DirectLiNGAM decides WHICH WAY they point (non-Gaussianity)
       |             bootstrap resampling gives each edge a confidence
       v
   scm.py            fit structural equations to the discovered graph
       |             do(X=x): cut X from its parents, propagate to its effects
       v
   recommend.py      smallest change to any set-point that reaches a risk target
       |             ranked by fraction of operating range consumed
       v
   validate.py       re-run the TRUE plant under that intervention and compare
```

### Why two discovery methods

Each is strong exactly where the other is weak.

**PC** tests conditional independence to find which pairs are adjacent. It is
good at the skeleton, but it can only orient edges up to a Markov equivalence
class — several orientations fit the data equally well and it has to guess. In
early runs it guessed `power_draw → bearing_temp`, which handed `power_draw` a
path to failure and would have broken the entire demo.

**DirectLiNGAM** exploits non-Gaussian noise to recover a full causal *order*,
committing to a direction for every pair — but it will cheerfully order
variables that are not adjacent at all.

So PC supplies the skeleton and LiNGAM orients it. Orienting a skeleton by a
total order also makes a cycle structurally impossible, which matters because
everything downstream needs a DAG to propagate through. The plant uses Laplace
noise rather than Gaussian for this reason: real sensor noise is heavy-tailed,
and under Gaussian noise edge direction is not identifiable from data at all.

### The only prior knowledge injected

A channel taxonomy — what *kind* of signal each column is. This is deployment
metadata, not the answer:

| Tier | Meaning | Columns |
|---|---|---|
| `SETPOINT` | an operator writes it; nothing in the machine causes it | ambient_temp, coolant_flow, feed_rate, tool_age |
| `PHYSICAL` | a measured quantity; may cause and be caused | spindle_load, bearing_temp, vibration, lubricant_visc, power_draw, failure_risk |
| `LOG` | software emits it; it records state, it cannot actuate | alarm_rate |

Without the `LOG` tier the engine concludes that alarms cause failures. Encoding
that an alarm *record* cannot actuate a machine is domain knowledge any real
deployment would have, and it is not the same as being told the answer.

---

## Honest limitations

These are stated because a system that cannot be wrong is not making
predictions.

**Two edges are missed.** `spindle_load → bearing_temp` and `tool_age →
spindle_load` do not survive discovery. The cause is diagnosed, not shrugged at:
conditioning on `lubricant_visc` and `failure_risk` together nearly reconstructs
`bearing_temp`, so everything else looks independent of it. That is a
faithfulness violation from near-deterministic proxies, a known failure mode of
constraint-based discovery — not a tuning problem. Capping the conditioning-set
size recovers those edges but introduces `power_draw → failure_risk`, a false
edge that would break the central claim, so the trade was refused. The
consequence is that effects through those paths are **understated**, and the
closed loop measures that gap rather than concealing it.

**The model is linear.** The plant's mechanisms are linear, so this is not a
mis-specification here, but it would be on a real machine. Linearity is also a
deliberate choice: every number in a recommendation traces back to a coefficient
an engineer can argue with. A nonlinear fit would predict better and explain
worse, and explanation is the deliverable.

**Residual autocorrelation is accepted, not solved.** Plant logs are heavily
autocorrelated, and constraint-based discovery assumes i.i.d. draws. Thinning to
a 40-minute stride handles most of it, but `tool_age` is a clock that ramps
between tool changes and `ambient_temp` carries a daily cycle — no stride
decorrelates a trend. Both are named in the ingest report, and the independence
test runs at a conservative α = 0.01 to compensate. 2,500 analysis rows are not
2,500 independent observations, and the dashboard says so.

**The data is simulated.** That is the point — it is what makes the engine
gradeable — but the discovery pipeline has not been exercised on a real plant,
where unmeasured confounders would be the dominant problem. Nothing here
assumes causal sufficiency is realistic; it assumes it is *testable*, which is a
weaker and more honest claim.

**Recommendations can extrapolate.** A linear fit will happily propose a
set-point beyond anything observed, and the arithmetic looks identical either
way. The recommender detects this, labels it, and ranks such options *below*
equally-sized changes that stay inside the data.

---

## Running it

```bash
pip install -r requirements.txt

python3 run_demo.py          # full pipeline, prints every number above (~1 min)
streamlit run app.py         # interactive dashboard
python3 tests/test_core.py   # 13 self-checks (~15s)
```

Individual stages are runnable on their own:

```bash
python3 -m causaltwin.plant       # simulate and summarise the plant
python3 -m causaltwin.ingest      # merge sources, show the thinning report
python3 -m causaltwin.discover    # discover and score against ground truth
python3 -m causaltwin.scm         # fitted equations + correlation vs causation
python3 -m causaltwin.recommend   # ranked interventions
python3 -m causaltwin.validate    # closed loop
```

### The dashboard

1. **Correlation is not a lever** — the paired bar chart and the full table,
   with the two impostors flagged
2. **The discovered causal graph** — set-points, outcome and rejected variables
   colour-coded; edges below 80% bootstrap confidence drawn dashed
3. **What-if simulator** — move any set-point, watch the intervention propagate
4. **Smallest effective intervention** — ranked by effort, with the causal path
   and its weakest-link confidence
5. **Closed loop** — press the button to re-run the true plant and compare

---

## What the brief asked for

| Required output | Where it lives |
|---|---|
| Working causal AI engine | `discover.py` + `scm.py`, end-to-end in `pipeline.py` |
| Dynamic causal graph | `discover.py` — PC skeleton, LiNGAM orientation, bootstrap confidence; rendered in dashboard §2 |
| What-if simulator | `scm.py:propagate` — the `do()` operator; dashboard §3 |
| Intervention recommendation engine | `recommend.py` — smallest change by operating-range fraction; dashboard §4 |
| Confidence / explanation layer | per-edge bootstrap confidence, weakest-link path confidence, extrapolation warnings, named causal paths |
| Demonstration on a dataset | `plant.py` — simulated CNC plant, 20,000 samples across two heterogeneous sources |

The brief's worked example was:

> *"Reducing parameter X by 7% is predicted to reduce failure probability by Y%,
> while changing parameter Z produces negligible improvement."*

CausalTwin's actual output at a high-risk operating point:

> **Change the tool 270 hours early (`tool_age` −90%) → failure probability
> 25.4% → 10.0%.** Confidence 100%, via `tool_age → vibration → failure_risk`.
> **`power_draw` produces no improvement at all** — it correlates at +0.78 but
> has no causal path to failure. Verified: forcing it on the true plant moves
> failure probability by 0.00%.

---

## Project layout

```
causaltwin/
  plant.py        ground-truth SCM and simulator (the oracle)
  ingest.py       heterogeneous merge, resampling, thinning
  discover.py     PC + DirectLiNGAM hybrid, bootstrap confidence, scoring
  scm.py          structural equation fit, do() operator, correlation vs causation
  recommend.py    minimal-intervention search with explanations
  validate.py     closed-loop validation against the true plant
  pipeline.py     assembles all of the above
app.py            Streamlit dashboard
run_demo.py       headless end-to-end demo
tests/test_core.py  13 self-checks
```
