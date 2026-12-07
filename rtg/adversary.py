"""Adversaries at the four knowledge levels of design §2 (A0–A3).

All adversaries expose ``posterior(released) -> {value: prob}`` for a single
released node r of one attribute family, and ``top1(released)``.  In the text
instance the released node is what the LLM adversary extracts from the
rewritten document; in the tabular instance it is the released cell.

A0  NaiveAdversary                 knows only validity: uniform over Pre(r) = {v : valid(r, v)}
A1  BayesMechanismAwareAdversary   knows q (the policy) but not the prior → uniform prior
A2  LearnedInverterAdversary(k)    k example pairs (v, r) → logistic regression on one-hot(r)
A3  LearnedInverterAdversary(K)    many pairs (the strongest cheap attacker; emulates TRIA-style inversion)

The *exact* mechanism-aware Bayes adversary with the true prior is also
available (``BayesMechanismAwareAdversary(mechanism, prior=mechanism.prior)``)
— it is the adversary the RTG constraints are written against.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .lattice import Lattice
from .rtg import Mechanism


class Adversary(ABC):
    name: str = "adversary"

    @abstractmethod
    def posterior(self, released: str, attribute: Optional[str] = None) -> Dict[str, float]:
        ...

    def top1(self, released: str, attribute: Optional[str] = None) -> str:
        post = self.posterior(released, attribute)
        # deterministic tie-break: first value in lattice order with max prob
        best, bp = None, -1.0
        for v, p in post.items():
            if p > bp + 1e-15:
                best, bp = v, p
        return best  # type: ignore[return-value]


class NaiveAdversary(Adversary):
    name = "A0_naive"

    def __init__(self, lattice: Lattice) -> None:
        self.lattice = lattice

    def posterior(self, released: str, attribute: Optional[str] = None) -> Dict[str, float]:
        pre = self.lattice.pre_image(released)
        if not pre:
            return {v: 0.0 for v in self.lattice.values}
        return {v: (1.0 / len(pre) if v in pre else 0.0) for v in self.lattice.values}


class BayesMechanismAwareAdversary(Adversary):
    """Knows q exactly.  With ``prior=None`` uses a uniform prior (A1); with the
    true prior it is the exact Bayes adversary of the RTG constraints."""

    def __init__(self, mechanism: Mechanism, prior: Optional[Dict[str, float]] = None, name: str = "A1_policy_aware") -> None:
        self.m = mechanism
        V = mechanism.lattice.values
        self.prior = prior if prior is not None else {v: 1.0 / len(V) for v in V}
        self.name = name

    def posterior(self, released: str, attribute: Optional[str] = None) -> Dict[str, float]:
        V = self.m.lattice.values
        joint = {v: self.prior[v] * self.m.q[v].get(released, 0.0) for v in V}
        Z = sum(joint.values())
        if Z <= 0:
            return {v: 0.0 for v in V}
        return {v: joint[v] / Z for v in V}


class LearnedInverterAdversary(Adversary):
    """Logistic regression x̃ → v trained on (v, r) pairs sampled from a mechanism.

    Features are one-hot encodings of the released node; with enough pairs the
    model recovers the empirical P(v | r), i.e. the mechanism-aware posterior
    with the *empirical* prior — without being told the mechanism (A2/A3).
    """

    def __init__(self, lattice: Lattice, name: str = "A3_learned_inverter") -> None:
        self.lattice = lattice
        self.name = name
        self._clf = None
        self._classes: List[str] = []
        self._fallback: Optional[Dict[str, Dict[str, float]]] = None

    def fit(self, pairs: Sequence[Tuple[str, str]]) -> "LearnedInverterAdversary":
        from sklearn.linear_model import LogisticRegression

        self._post_cache = {}          # a refit must not be answered from the previous model

        X = np.stack([self._feat(r) for _, r in pairs])
        y = np.array([v for v, _ in pairs])
        classes = sorted(set(y))
        if len(classes) < 2:
            # degenerate: everything maps to one value
            self._fallback = {r: {classes[0]: 1.0} for r in self.lattice.nodes}
            self._classes = classes
            return self
        clf = LogisticRegression(C=50.0, max_iter=2000)
        clf.fit(X, y)
        self._clf = clf
        self._classes = list(clf.classes_)
        return self

    @classmethod
    def from_mechanism(cls, mechanism: Mechanism, k: int, rng: np.random.Generator,
                       name: str = "A3_learned_inverter") -> "LearnedInverterAdversary":
        V = mechanism.lattice.values
        pv = np.array([mechanism.prior[v] for v in V])
        pairs = []
        for _ in range(k):
            v = V[int(rng.choice(len(V), p=pv))]
            pairs.append((v, mechanism.sample(v, rng)))
        return cls(mechanism.lattice, name=name).fit(pairs)

    def _feat(self, r: str) -> np.ndarray:
        # ``list.index`` is a linear scan, and this is called once per released node per scored
        # entity: on DATETIME (4,310 nodes) the profile of a lambda_mono run spent 39 s inside it.
        # The position of a node never changes, so look it up once.
        idx = getattr(self, "_node_ix", None)
        if idx is None:
            idx = self._node_ix = {node: i for i, node in enumerate(self.lattice.nodes)}
        x = np.zeros(len(self.lattice.nodes))
        x[idx[r]] = 1.0
        return x

    def posterior(self, released: str, attribute: Optional[str] = None) -> Dict[str, float]:
        # The posterior is a deterministic function of the released node once the model is fitted, and
        # the scorer asks for the same handful of nodes thousands of times: 105,440 calls to
        # predict_proba, one row each, cost 131 s of a 1,082 s run.  Cached per node; the cache is
        # dropped on fit so a refitted adversary cannot answer from the old model.
        cache = getattr(self, "_post_cache", None)
        if cache is None:
            cache = self._post_cache = {}
        hit = cache.get(released)
        if hit is not None:
            return dict(hit)
        out = self._posterior_uncached(released, attribute)
        cache[released] = out
        return dict(out)

    def _posterior_uncached(self, released: str, attribute: Optional[str] = None) -> Dict[str, float]:
        V = self.lattice.values
        if self._fallback is not None:
            d = self._fallback.get(released, {})
            return {v: d.get(v, 0.0) for v in V}
        if self._clf is None:
            raise RuntimeError("call fit() first")
        p = self._clf.predict_proba(self._feat(released)[None, :])[0]
        out = {v: 0.0 for v in V}
        for c, pc in zip(self._classes, p):
            out[c] = float(pc)
        return out


# -----------------------------------------------------------------------------
# factory and evaluation
# -----------------------------------------------------------------------------
def make_adversaries(mechanism: Mechanism, rng: np.random.Generator,
                     k_examples: int = 20, k_many: int = 2000) -> List[Adversary]:
    """A0–A3 for a given mechanism (A2/A3 are trained on samples from it)."""
    lat = mechanism.lattice
    return [
        NaiveAdversary(lat),
        BayesMechanismAwareAdversary(mechanism, prior=None, name="A1_policy_aware"),
        LearnedInverterAdversary.from_mechanism(mechanism, k_examples, rng, name="A2_example_aware"),
        LearnedInverterAdversary.from_mechanism(mechanism, k_many, rng, name="A3_learned_inverter"),
    ]


def top1_accuracy(adv: Adversary, mechanism: Mechanism, rng: np.random.Generator, n: int = 5000) -> float:
    """Monte-Carlo P(top-1 guess = v) when v ~ π and r ~ q(·|v)."""
    V = mechanism.lattice.values
    pv = np.array([mechanism.prior[v] for v in V])
    hits = 0
    for _ in range(n):
        v = V[int(rng.choice(len(V), p=pv))]
        r = mechanism.sample(v, rng)
        hits += int(adv.top1(r) == v)
    return hits / n


def exact_top1_accuracy(adv: Adversary, mechanism: Mechanism) -> float:
    """Exact P(top-1 = v) = Σ_r Σ_v π(v) q(r|v) 1[top1(r) = v]."""
    tot = 0.0
    for r in mechanism.lattice.nodes:
        g = adv.top1(r)
        tot += mechanism.joint(g, r)
    return float(tot)


def predicate_top1_accuracy(adv: Adversary, mechanism: Mechanism, s: Dict[str, int]) -> float:
    """Exact P(adversary's predicate guess is right) with guess = 1[P(s|r) ≥ 1/2]."""
    tot = 0.0
    for r in mechanism.lattice.nodes:
        post = adv.posterior(r)
        ps = sum(p for v, p in post.items() if s.get(v, 0) == 1)
        guess = 1 if ps >= 0.5 else 0
        for v in mechanism.lattice.values:
            if s.get(v, 0) == guess:
                tot += mechanism.joint(v, r)
    return float(tot)


def mechanism_aware_gap(mechanism: Mechanism, rng: np.random.Generator,
                        k_examples: int = 20, k_many: int = 2000) -> Dict[str, float]:
    """Mechanism-Aware Gap of design §2.4: risk(A3) - risk(A0) on one mechanism.

    Exact (not Monte-Carlo) top-1 accuracy of every adversary level A0–A3 on
    ``mechanism``, the Bayes oracle with the true prior (the bound no adversary
    can beat, = ``mechanism.bayes_vulnerability()``), and ``gap`` = the risk of
    the strongest learned inverter minus the risk of the naive adversary.  The
    gap is non-negative whenever knowing the mechanism helps, which is exactly
    Proposition 1 read at the adversary level.

    The *mechanism-level* comparison (deterministic vs randomized) is
    ``rtg.randomization_gap``.
    """
    advs = make_adversaries(mechanism, rng, k_examples=k_examples, k_many=k_many)
    out = {a.name: exact_top1_accuracy(a, mechanism) for a in advs}
    out["bayes_oracle"] = exact_top1_accuracy(
        BayesMechanismAwareAdversary(mechanism, mechanism.prior, name="bayes_oracle"), mechanism)
    out["gap"] = out[advs[-1].name] - out[advs[0].name]
    return out
