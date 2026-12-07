# SNH'26 submission pack — CausalTwin (SNH-AI-01)

Everything you need to fill the form and record the video. Copy-paste the
blocks below straight into the fields.

---

## 1. Form fields — copy-paste ready

### Problem Statement

> Most AI systems are good at predicting *what* will happen and weak at
> establishing *why*. In a plant with dozens of interacting sensors, a model
> can report that a failure is likely, but it cannot distinguish "sensor X is
> correlated with the failure" from "changing sensor X would prevent the
> failure." Those are different questions, and only the second one tells an
> engineer what to do. Ranking sensors by correlation — which is what a
> feature-importance readout amounts to — gets the answer wrong in both
> directions: it promotes variables that merely share a cause with failure or
> sit downstream of it, and it buries genuine control levers whose influence is
> already being used well.

### Proposed Solution

> CausalTwin is a causal digital twin that builds a causal graph of a machine
> from observational logs, simulates interventions on it, and recommends the
> smallest change that prevents a predicted failure — then verifies that
> recommendation against the real system.
>
> It ingests two heterogeneous sources (continuous 5-minute sensor series and a
> discrete alarm/maintenance event log), merges and thins them for
> autocorrelation, and discovers structure with a hybrid of two complementary
> methods: the PC algorithm decides which variables are adjacent via
> conditional-independence testing, and DirectLiNGAM decides which way each
> edge points by exploiting non-Gaussian noise. Bootstrap resampling gives every
> edge a confidence score. Structural equations are fitted to the discovered
> graph, and do(X = x) is implemented by cutting a variable from its parents and
> propagating only its effects — which is what separates intervention from
> correlation. A recommender then solves for the smallest set-point change that
> brings failure probability under target, ranked by the fraction of each
> lever's operating range it consumes, with the causal path and its
> weakest-link confidence attached, and a warning when a proposal would
> extrapolate beyond observed data.
>
> The distinguishing feature is that the system is graded rather than asserted.
> The plant is a simulator with a known structural causal model, which the
> engine is walled off from and never reads. That makes three things
> measurable: the discovered graph is scored against ground truth (12 of 14
> edges exactly correct, 100% precision, zero spurious and zero reversed edges);
> every recommendation is carried out on the true plant and the predicted effect
> compared against the measured one; and, decisively, the variables the engine
> *refuses* to act on are force-intervened on the true plant to confirm nothing
> happens. Two planted impostors — a power meter reading that correlates +0.78
> with failure, and an alarm rate that correlates +0.73 because it is downstream
> of failure — are both correctly identified as having zero causal effect, and
> forcing them far outside their normal range moves failure probability by
> 0.00%, exactly as predicted. A correlation-ranked system would have
> recommended both.

### Technologies Used

> Python 3, NumPy, pandas, SciPy, scikit-learn, causal-learn (PC algorithm and
> DirectLiNGAM), NetworkX, Matplotlib, Streamlit, pytest-style assertion suite

---

## 2. Demo video script (target 4:30, hard limit 5:00)

**Record this first, before anything else tomorrow — it's the only deliverable
that needs your voice and can't be rushed at the end.**

### Before you hit record

1. Run `python3 run_demo.py` and let it finish, so the full output is already
   in your terminal. **Do not run it live** — it takes about a minute and
   that's a minute of dead air.
2. In a second tab, have `streamlit run app.py` already loaded in the browser,
   scrolled to the top.
3. Have the PDF of the deck open in a third window.
4. Terminal font size up to ~16pt so it's readable at 1080p.

### The script

**0:00 – 0:25 · The problem** *(deck slide 2)*

> "Most AI systems are good at predicting that something will fail. They're
> much weaker at telling you why — or what to change. A model that says
> 'bearing temperature indicates 82% failure probability' has named a symptom.
> The engineer still has to guess which knob to turn."

**0:25 – 1:00 · The trap** *(deck slide 3)*

> "And the ranking they're handed is built from correlation, which misleads in
> three ways. A variable can correlate strongly because it shares a cause with
> failure. It can correlate because it's *downstream* of failure — the log of
> the problem, not the cause. And a real lever can look weak precisely because
> the plant already uses it well. CausalTwin is built to tell these apart."

**1:00 – 1:30 · What it is** *(deck slide 5)*

> "Six stages. A plant simulator with a known causal structure; an ingest layer
> that merges continuous sensors with a discrete event log; causal discovery;
> a structural model with a do-operator; a recommender; and — the part that
> matters most — a validator."

**1:30 – 2:30 · The headline result** *(scroll terminal to section 2)*

> "Here's the engine's output on observational data it's never been told the
> answers for. Look at `power_draw`. It correlates **0.78** with failure —
> that's higher than `feed_rate`, which is a real control lever. A
> feature-importance model puts it near the top of the list. Its causal effect
> is **exactly zero**. Same with `alarm_rate` at 0.73 — it's downstream of
> failure, so acting on it is meaningless. And look at `coolant_flow`: it
> correlates at only −0.38, but its causal effect is the *larger* number. The
> correlation ranking is wrong in both directions."

**2:30 – 3:20 · The closed loop** *(scroll to section 4)*

> "Now the part I think is the real contribution. We don't just assert the
> graph is causal — we act on it. The engine recommends changing the tool 270
> hours early. We re-run the true plant with that intervention: predicted
> −2.1%, actually measured −3.3%. Direction right, magnitude in the right band,
> and the 37% gap is honestly reported — it's caused by two edges the discovery
> step missed, which I'll come back to.
>
> Then the decisive test. We take the two variables the engine *refused* to act
> on and force them far outside their normal range on the true plant.
> **Nothing happens. 0.00% both times** — exactly what the engine predicted,
> having never seen the plant's true edge list."

**3:20 – 4:05 · The dashboard** *(switch to browser)*

> "The same thing interactively. Here's the discovered graph — notice the shape:
> `power_draw` is a dead-end leaf, `alarm_rate` hangs off `failure_risk`. The
> structure itself shows why neither can be acted on. These sliders are the
> what-if simulator — moving a set-point propagates through the graph. And the
> recommender ranks interventions by how much of each lever's range they use,
> flagging any that would extrapolate past the observed data."

**4:05 – 4:30 · Honesty and close** *(deck slide 11, then 9)*

> "What it doesn't do: effect sizes are understated because of those two missed
> edges — a faithfulness violation from near-deterministic proxies, which I
> diagnosed rather than papered over. The model is linear. The data is
> simulated — and that's deliberate, because it's the only way to grade whether
> the engine recovered reality.
>
> Twelve of fourteen edges exactly right, 100% precision, zero reversed edges,
> thirteen self-checks passing. Thanks for watching."

### Recording tips

- QuickTime → File → New Screen Recording, or press ⌘⇧5. Record the whole
  screen, not a window, so switching tabs is smooth.
- Say the numbers out loud — judges skim; the audio carries the claims.
- One take is fine. Small stumbles are normal and nobody rewinds.
- Upload to YouTube as **Unlisted** (not Private — judges won't be able to open
  Private).

---

## 3. Checklist before you hit Submit

- [ ] Registration ID — `SNH-7K2MQ`
- [ ] Project ID — `SNH-FX8HHETS`
- [ ] Full name, email, mobile
- [ ] Problem Statement — paste from §1
- [ ] Proposed Solution — paste from §1
- [ ] Technologies Used — paste from §1
- [ ] PPT Drive link — upload the PDF, set sharing to **Anyone with the link →
      Viewer**, then open the link in a private window to confirm it opens
- [ ] GitHub link — `https://github.com/AnnwesaDas/causaltwin` — must be **Public**; open it logged out to confirm
- [ ] Demo video — YouTube **Unlisted**, under 5:00; open it logged out to confirm
- [ ] Submit with hours to spare, not minutes
