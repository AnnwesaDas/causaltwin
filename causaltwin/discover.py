"""
Causal discovery: build a directed graph from observational plant data.

Two independent methods are combined, because each is strong exactly where the
other is weak.

  PC (constraint-based)       finds which pairs are adjacent by testing
                             conditional independence. Good at the skeleton,
                             but it can only orient edges up to a Markov
                             equivalence class -- several orientations fit the
                             data equally well, and it has to guess.

  DirectLiNGAM (functional)  recovers a full causal *order* by exploiting
                             non-Gaussianity of the noise. It commits to a
                             direction for every pair, but it will happily
                             place an edge between variables that are not
                             actually adjacent.

So: PC decides *which* edges exist, LiNGAM decides *which way they point*.
Orienting a skeleton by a total order also makes a cycle impossible, which
matters because everything downstream needs a DAG to propagate through.

The only prior knowledge injected is a channel taxonomy -- what *kind* of
signal each column is. That is deployment metadata, not the answer:

  SETPOINT   an operator writes it; nothing inside the machine causes it
  PHYSICAL   a measured physical quantity; may cause and be caused
  LOG        a record emitted by software; it reports state, it cannot
             actuate anything, so it is a sink

Without the LOG tier the engine concludes that alarms cause failures, which is
backwards and is exactly the mistake the project exists to prevent.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    import causallearn.search.FCMBased.lingam as lingam
    from causallearn.search.ConstraintBased.PC import pc
    from causallearn.utils.PCUtils.BackgroundKnowledge import BackgroundKnowledge

# Channel taxonomy: the engine's only prior. Deliberately kept in this module
# rather than in plant.py, so it cannot accidentally read the ground truth.
SETPOINT_CHANNELS = ["ambient_temp", "coolant_flow", "feed_rate", "tool_age"]
LOG_CHANNELS = ["alarm_rate"]

ALPHA = 0.01  # conservative: residual autocorrelation inflates significance


@dataclass
class CausalModel:
    """A discovered graph plus the evidence behind it."""

    edges: list[tuple[str, str]]
    order: list[str]
    skeleton: set[frozenset]
    variables: list[str]
    confidence: dict[tuple[str, str], float] = field(default_factory=dict)
    alpha: float = ALPHA

    def parents(self, node: str) -> list[str]:
        return [u for u, v in self.edges if v == node]

    def children(self, node: str) -> list[str]:
        return [v for u, v in self.edges if u == node]

    def ancestors(self, node: str) -> set[str]:
        found: set[str] = set()
        stack = list(self.parents(node))
        while stack:
            current = stack.pop()
            if current not in found:
                found.add(current)
                stack.extend(self.parents(current))
        return found

    def descendants(self, node: str) -> set[str]:
        found: set[str] = set()
        stack = list(self.children(node))
        while stack:
            current = stack.pop()
            if current not in found:
                found.add(current)
                stack.extend(self.children(current))
        return found

    def has_path(self, source: str, target: str) -> bool:
        """Is there a directed path source -> ... -> target?"""
        return target in self.descendants(source)

    def topological_order(self) -> list[str]:
        """Variables ordered so every parent precedes its children."""
        rank = {name: i for i, name in enumerate(self.order)}
        return sorted(self.variables, key=lambda n: rank.get(n, len(rank)))

    def to_networkx(self):
        """DiGraph view, for path enumeration and dashboard layout."""
        import networkx as nx

        graph = nx.DiGraph()
        graph.add_nodes_from(self.variables)
        for u, v in self.edges:
            graph.add_edge(u, v, confidence=self.confidence.get((u, v), float("nan")))
        return graph

    def paths(self, source: str, target: str) -> list[list[str]]:
        """Every directed path source -> ... -> target, shortest first."""
        import networkx as nx

        try:
            found = list(nx.all_simple_paths(self.to_networkx(), source, target))
        except (nx.NetworkXNoPath, nx.NodeNotFound):
            return []
        return sorted(found, key=len)


def _tier_of(name: str) -> int:
    if name in SETPOINT_CHANNELS:
        return 0
    if name in LOG_CHANNELS:
        return 2
    return 1


def _pc_skeleton(data: np.ndarray, names: list[str], alpha: float) -> set[frozenset]:
    """Adjacency only -- we deliberately throw away PC's own orientations."""
    probe = pc(data, alpha=alpha, indep_test="fisherz", node_names=names, show_progress=False)

    knowledge = BackgroundKnowledge()
    for node in probe.G.get_nodes():
        knowledge.add_node_to_tier(node, _tier_of(node.get_name()))

    graph = pc(
        data,
        alpha=alpha,
        indep_test="fisherz",
        node_names=names,
        background_knowledge=knowledge,
        show_progress=False,
    )

    matrix = graph.G.graph
    skeleton: set[frozenset] = set()
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            if matrix[i, j] != 0 or matrix[j, i] != 0:
                skeleton.add(frozenset((names[i], names[j])))
    return skeleton


def _lingam_order(data: np.ndarray, names: list[str]) -> list[str]:
    """
    Causal order from non-Gaussianity, with log channels forced to the end.

    A log channel is a sink by construction, so we place it last rather than
    trusting LiNGAM's position for it. Smoothed count data is close to Gaussian
    (a rolling mean of Poisson draws tends that way), which is precisely the
    regime where LiNGAM has least to work with.
    """
    model = lingam.DirectLiNGAM()
    model.fit(data)
    order = [names[i] for i in model.causal_order_]

    sinks = [n for n in order if n in LOG_CHANNELS]
    return [n for n in order if n not in LOG_CHANNELS] + sinks


def discover(frame: pd.DataFrame, alpha: float = ALPHA) -> CausalModel:
    """Run the hybrid pipeline on an already-thinned analysis frame."""
    names = list(frame.columns)
    data = frame.to_numpy(dtype=float)

    skeleton = _pc_skeleton(data, names, alpha)
    order = _lingam_order(data, names)
    rank = {name: i for i, name in enumerate(order)}

    edges = []
    for pair in skeleton:
        a, b = tuple(pair)
        edges.append((a, b) if rank[a] < rank[b] else (b, a))

    return CausalModel(
        edges=sorted(edges),
        order=order,
        skeleton=skeleton,
        variables=names,
        alpha=alpha,
    )


def bootstrap_confidence(
    frame: pd.DataFrame,
    n_boot: int = 25,
    alpha: float = ALPHA,
    seed: int = 11,
) -> dict[tuple[str, str], float]:
    """
    Per-edge confidence: how often the edge survives resampling.

    This is the honest version of a confidence score. An edge that appears in
    24 of 25 resamples is one we can act on; an edge that appears in 9 is a
    coin flip and the recommender should say so rather than quoting a
    precise-looking effect size built on it.
    """
    rng = np.random.default_rng(seed)
    tally: dict[tuple[str, str], int] = {}

    for _ in range(n_boot):
        rows = rng.integers(0, len(frame), size=len(frame))
        sample = frame.iloc[rows].reset_index(drop=True)
        try:
            model = discover(sample, alpha=alpha)
        except Exception:
            # A degenerate resample (a near-constant column) can make the
            # independence test fail. Skipping it is correct: it contributes no
            # evidence either way.
            continue
        for edge in model.edges:
            tally[edge] = tally.get(edge, 0) + 1

    return {edge: count / n_boot for edge, count in sorted(tally.items())}


def score(learned: list[tuple[str, str]], truth: list[tuple[str, str]], variables: list[str]) -> dict:
    """
    Compare a learned graph against ground truth.

    SHD counts, over every unordered pair, whether the learned relationship
    (absent / forward / reverse) differs from the truth. One mistake per pair,
    so a reversal costs the same as a wrong presence -- which is the point,
    because a reversed edge is just as misleading to an engineer.
    """
    learned_set, true_set = set(learned), set(truth)

    correct = learned_set & true_set
    precision = len(correct) / len(learned_set) if learned_set else 0.0
    recall = len(correct) / len(true_set) if true_set else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0

    def relation(edges: set, a: str, b: str) -> int:
        if (a, b) in edges:
            return 1
        if (b, a) in edges:
            return -1
        return 0

    shd = 0
    reversed_edges = []
    for i, a in enumerate(variables):
        for b in variables[i + 1 :]:
            got, want = relation(learned_set, a, b), relation(true_set, a, b)
            if got != want:
                shd += 1
                if got == -want and want != 0:
                    reversed_edges.append((b, a) if want == 1 else (a, b))

    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "shd": shd,
        "n_learned": len(learned_set),
        "n_true": len(true_set),
        "n_correct": len(correct),
        "missing": sorted(true_set - learned_set),
        "spurious": sorted(e for e in learned_set if e not in true_set and (e[1], e[0]) not in true_set),
        "reversed": sorted(reversed_edges),
    }


if __name__ == "__main__":
    import time

    from .ingest import discovery_frame, load, merge_events
    from .plant import TRUE_EDGES, simulate

    sensors, events = simulate()
    merged = merge_events(sensors, events)
    frame, report = discovery_frame(merged)

    print(f"analysis frame: {report['effective_rows']} rows (stride {report['stride']}), "
          f"{len(report['columns'])} variables")
    print(f"trend-dominated (cannot be thinned away): {report['trend_dominated']}")

    start = time.time()
    model = discover(frame)
    print(f"\ndiscovery took {time.time() - start:.1f}s")

    result = score(model.edges, TRUE_EDGES, model.variables)
    print(f"\n=== recovery vs ground truth ===")
    print(f"  precision {result['precision']:.2f}   recall {result['recall']:.2f}   "
          f"F1 {result['f1']:.2f}   SHD {result['shd']}")
    print(f"  {result['n_correct']}/{result['n_true']} edges exactly correct, "
          f"{len(result['spurious'])} spurious, {len(result['reversed'])} reversed")
    if result["missing"]:
        print(f"  missing: {result['missing']}")
    if result["spurious"]:
        print(f"  spurious: {result['spurious']}")
    if result["reversed"]:
        print(f"  reversed: {result['reversed']}")

    print("\n=== the two traps ===")
    for trap in ["power_draw", "alarm_rate"]:
        reaches = model.has_path(trap, "failure_risk")
        print(f"  {trap:12s} -> failure_risk reachable? {reaches}   "
              f"(correct answer: False)")

    start = time.time()
    confidence = bootstrap_confidence(frame, n_boot=25)
    print(f"\nbootstrap ({time.time() - start:.0f}s) -- least stable edges:")
    for edge, freq in sorted(confidence.items(), key=lambda kv: kv[1])[:5]:
        print(f"  {freq:5.0%}  {edge[0]} -> {edge[1]}")
