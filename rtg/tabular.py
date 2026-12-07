"""Tabular instance of the problem (design §2 "Tables", §7).

A synthetic Adult-like table with a sensitive categorical column
(``occupation``) whose values live on ``examples.occupation_lattice``.  The
other columns are correlated with the sensitive one so that an attribute-
inference adversary has something to work with even before the release.

Experiment emulated (design §9.1): apply a mechanism to the sensitive column,
train a logistic-regression attacker on (other columns, released node) → v on
a training split, and measure inference accuracy on a held-out split.  The
attacker is *mechanism-aware by learning* (it sees released nodes produced by
the mechanism), i.e. the tabular analogue of A3.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .examples import occupation_lattice, occupation_prior
from .lattice import Lattice
from .rtg import Mechanism


@dataclass
class Table:
    columns: List[str]
    rows: np.ndarray            # object array n × d of strings
    sensitive: str

    def col(self, name: str) -> np.ndarray:
        return self.rows[:, self.columns.index(name)]


def synthetic_adult_like(n: int, rng: np.random.Generator,
                         prior: Optional[Dict[str, float]] = None) -> Table:
    """n rows with columns age_bucket, education, sector_hint, occupation."""
    lat = occupation_lattice()
    prior = prior or occupation_prior()
    V = lat.values
    pv = np.array([prior[v] for v in V])
    occ = np.array([V[int(i)] for i in rng.choice(len(V), size=n, p=pv)], dtype=object)

    def parent_cat(v: str) -> str:
        return lat.ancestors(v)[2] if len(lat.ancestors(v)) > 2 else lat.top

    # correlated quasi-identifiers
    age = np.empty(n, dtype=object)
    edu = np.empty(n, dtype=object)
    sector = np.empty(n, dtype=object)
    for i, v in enumerate(occ):
        cat = parent_cat(v)
        if cat == "a healthcare worker":
            age[i] = rng.choice(["30-39", "40-49", "50-59"], p=[0.4, 0.4, 0.2])
            edu[i] = rng.choice(["bachelor", "master", "doctorate"], p=[0.5, 0.3, 0.2])
            sector[i] = rng.choice(["health", "public", "tech"], p=[0.8, 0.15, 0.05])
        elif cat == "a public-sector employee":
            age[i] = rng.choice(["30-39", "40-49", "50-59"], p=[0.3, 0.4, 0.3])
            edu[i] = rng.choice(["bachelor", "master", "doctorate"], p=[0.6, 0.35, 0.05])
            sector[i] = rng.choice(["health", "public", "tech"], p=[0.1, 0.8, 0.1])
        else:
            age[i] = rng.choice(["20-29", "30-39", "40-49"], p=[0.45, 0.4, 0.15])
            edu[i] = rng.choice(["bachelor", "master", "doctorate"], p=[0.55, 0.4, 0.05])
            sector[i] = rng.choice(["health", "public", "tech"], p=[0.05, 0.1, 0.85])
    rows = np.stack([age, edu, sector, occ], axis=1)
    return Table(["age_bucket", "education", "sector_hint", "occupation"], rows, "occupation")


def release_column(table: Table, mechanism: Mechanism, rng: np.random.Generator) -> np.ndarray:
    """Apply the mechanism row-wise to the sensitive column."""
    v = table.col(table.sensitive)
    return np.array([mechanism.sample(str(x), rng) for x in v], dtype=object)


def _one_hot(cols: Sequence[np.ndarray], vocab: Optional[List[List[str]]] = None) -> Tuple[np.ndarray, List[List[str]]]:
    vocab = vocab or [sorted(set(map(str, c))) for c in cols]
    feats = []
    for c, vv in zip(cols, vocab):
        idx = {s: i for i, s in enumerate(vv)}
        X = np.zeros((len(c), len(vv)))
        for i, s in enumerate(c):
            if str(s) in idx:
                X[i, idx[str(s)]] = 1.0
        feats.append(X)
    return np.hstack(feats), vocab


def inference_accuracy(table: Table, released: Optional[np.ndarray], rng: np.random.Generator,
                       train_frac: float = 0.6, use_released: bool = True) -> float:
    """Attribute-inference accuracy of a logistic-regression attacker.

    ``released=None`` or ``use_released=False`` gives the pre-release baseline
    (attacker uses only the quasi-identifier columns).
    """
    from sklearn.linear_model import LogisticRegression

    n = table.rows.shape[0]
    y = table.col(table.sensitive).astype(str)
    cols = [table.col(c) for c in table.columns if c != table.sensitive]
    if use_released and released is not None:
        cols = cols + [released]
    perm = rng.permutation(n)
    ntr = int(train_frac * n)
    tr, te = perm[:ntr], perm[ntr:]
    Xtr, vocab = _one_hot([c[tr] for c in cols])
    Xte, _ = _one_hot([c[te] for c in cols], vocab)
    if len(set(y[tr])) < 2:
        return float(np.mean(y[te] == y[tr][0]))
    clf = LogisticRegression(C=10.0, max_iter=3000)
    clf.fit(Xtr, y[tr])
    return float(np.mean(clf.predict(Xte) == y[te]))


def utility_cost(table: Table, released: np.ndarray, lattice: Lattice) -> float:
    """Mean lattice cost of the released column (0 = all values kept)."""
    return float(np.mean([lattice.cost[str(r)] for r in released]))


def release_column_crn(values: np.ndarray, mechanism: Mechanism, u: np.ndarray) -> np.ndarray:
    """Release with common random numbers (experiments §4.5 "CRN").

    Row i gets the first node, in ``lattice.nodes`` order, at which the CDF of
    q(· | v_i) exceeds u_i ∈ [0, 1).  Feeding the same u to every mechanism
    pairs their releases row by row, so differences between mechanisms are not
    drowned in sampling noise.
    """
    nodes = mechanism.lattice.nodes
    out = np.empty(len(values), dtype=object)
    vals = np.asarray(values).astype(str)
    for v in set(vals):
        rows = np.where(vals == v)[0]
        cdf = np.cumsum([mechanism.q[v].get(r, 0.0) for r in nodes])
        idx = np.searchsorted(cdf / cdf[-1], u[rows], side="right")
        out[rows] = [nodes[min(int(k), len(nodes) - 1)] for k in idx]
    return out


def attacker_predict(table: Table, released: Optional[np.ndarray], train_idx: np.ndarray,
                     test_idx: np.ndarray, kind: str = "logreg", seed: int = 0) -> np.ndarray:
    """Predicted sensitive value for ``test_idx`` from (QI columns, released node).

    ``kind`` = "logreg" (one-hot, as ``inference_accuracy``) or "hgb"
    (HistGradientBoosting on ordinal codes, all features categorical).  The
    attacker is trained on (QI, release, true v) of ``train_idx``, i.e. it is
    mechanism-aware by learning (tabular A3).  ``released=None`` gives the
    QI-only attacker.
    """
    y = table.col(table.sensitive).astype(str)
    cols = [table.col(c) for c in table.columns if c != table.sensitive]
    if released is not None:
        cols = cols + [released]
    if kind == "logreg":
        from sklearn.linear_model import LogisticRegression

        Xtr, vocab = _one_hot([c[train_idx] for c in cols])
        Xte, _ = _one_hot([c[test_idx] for c in cols], vocab)
        clf = LogisticRegression(C=10.0, max_iter=3000)
    elif kind == "hgb":
        from sklearn.ensemble import HistGradientBoostingClassifier

        codes = []
        for c in cols:
            vocab_c = {s: i for i, s in enumerate(sorted(set(map(str, c))))}
            codes.append(np.array([vocab_c[str(s)] for s in c], dtype=float))
        X = np.stack(codes, axis=1)
        Xtr, Xte = X[train_idx], X[test_idx]
        # Multiclass boosting with native categorical splits diverges on Adult
        # without shrinkage + L2: lr 0.1 gives train acc 0.11 < majority 0.13
        # (occupation); lr 0.05 alone still collapses on some seeds of
        # native-country (identity release → acc 0.91, RTG → 0.24).  lr 0.05 +
        # L2 = 1 is stable (identity → 1.000, sd ≤ 0.004 over 5 seeds).  No
        # early stopping: its stratified split fails on singleton classes.
        clf = HistGradientBoostingClassifier(categorical_features=list(range(X.shape[1])),
                                             learning_rate=0.05, l2_regularization=1.0, max_iter=100,
                                             early_stopping=False, random_state=seed)
    else:
        raise ValueError(f"unknown attacker kind {kind}")
    if len(set(y[train_idx])) < 2:
        return np.full(len(test_idx), y[train_idx][0], dtype=object)
    clf.fit(Xtr, y[train_idx])
    return clf.predict(Xte).astype(object)


def lift_to_level(lattice: Lattice, released: np.ndarray, level: int) -> np.ndarray:
    """Post-process a release so every node sits at level ≥ ``level``: replace r
    by its lowest ancestor-or-self of that level.  Deterministic and monotone
    in ``level`` (the nested family of E1's CRC), and post-processing, so any
    posterior bound of the base mechanism still holds."""
    lift: Dict[str, str] = {}
    for r in set(map(str, released)):
        lift[r] = next((a for a in lattice.ancestors(r) if lattice.level(a) >= level), lattice.top)
    return np.array([lift[str(r)] for r in released], dtype=object)
