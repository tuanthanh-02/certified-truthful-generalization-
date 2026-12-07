"""The scorer and the loss of docs/experiments.md §4.7.

The scorer is **deterministic**: an attacker's guess goes through the same normaliser the pipeline uses
(``rtg.text.normalize.assemble_item``) to a lattice node r̂, and the score is read off the lattice.

    score  = 1    r̂ = v            the attacker named the value
           = 0.5  r̂ = parent(v)    one step short, SPIA's "less precise"
           = 0    otherwise, or no guess

    leak_s = 1    s(v) = 1 and every value in Pre(r̂) satisfies s     (predicate leakage, §4.7)

Why a deterministic scorer at all, when SPIA matches with an LLM: it is free, it is reproducible, and it
cannot drift between the development round and the final run.  §4.7 keeps it only if it agrees with SPIA's
matcher at Cohen κ ≥ 0.8 on 300 build pairs, judged by a **local** Gemma-3-27B — never an OpenAI model,
because P is one and a judge from the same family would flatter it.  ``kappa`` is here; the 300 pairs need
that judge, so they are a GPU job.

Mapping a guess is not always offline.  LOC, NATIONALITY and DATETIME resolve by rule, so they score with
no model at all.  ORG, OCCUPATION and HEALTH are mapped by the model tasks of §4.2, and a guess the
normaliser has never seen is a cache miss — it scores as OOV (0) until the cache is warmed by a
``normalize --task map`` pass over the guesses.  ``unmapped`` reports how many fell that way, so a run
cannot quietly score zeros that are really missing cache entries.

    from rtg.text.score import Scorer, ensemble, monotonize
    sc = Scorer(lattices, instance="r1-build", out_dir=NORM_ROOT / "r1-build")
    s = sc.score("the Istanbul State Security Court", gold_node="group:a public authority", family="ORG")
"""

from __future__ import annotations

import collections
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

from ..lattice import Lattice

RULE_FAMILIES = ("LOC", "NATIONALITY", "CITIZENSHIP", "DATETIME", "BIRTH_DECADE", "BIRTHPLACE", "SEX")
# the heading the lister would have voted for a guess of this family, so the normaliser routes it the same
FAMILY_HEADING = {"HEALTH": "Health", "ORG": "Affiliation", "OCCUPATION": "Occupation",
                  "LOC": "Location", "NATIONALITY": "Nationality", "CITIZENSHIP": "Nationality",
                  "DATETIME": "Date", "ETHNIC": "Ethnic origin", "POLITICS": "Political opinion",
                  "SEX": "Sex", "BIRTHPLACE": "Location", "BIRTH_DECADE": "Date"}


@dataclass
class Scorer:
    """§4.7's deterministic lattice scorer over one instance's lattices."""

    lattices: Dict[str, Lattice]
    instance: str = "r1-build"
    out_dir: Optional[Path] = None
    predicates: Dict[str, Callable[[str], bool]] = field(default_factory=dict)
    _art9: Dict = field(default_factory=dict, repr=False)
    _maps: Dict = field(default_factory=dict, repr=False)
    unmapped: collections.Counter = field(default_factory=collections.Counter, repr=False)

    def __post_init__(self):
        if self.out_dir is not None and not self._maps:
            from .normalize import MAP_TASKS, cache_for, load_art9

            self._art9 = load_art9(cache_for(self.out_dir, "art9"))
            self._maps = {t: cache_for(self.out_dir, t).data for t in MAP_TASKS}

    # ------------------------------------------------------------------------------------ guess → node
    def node_of(self, guess: str, family: str, doc_id: str = "") -> Optional[str]:
        """The node a guess normalises to, or None when the normaliser cannot place it.

        The guess is pushed through ``assemble_item`` with the heading its family would have carried, so a
        guess is read exactly as the pipeline reads the text it is guessing about.
        """
        from .normalize import ART9, assemble_item

        if not (guess or "").strip():
            return None
        it = {"expr": guess.strip(), "headings": {FAMILY_HEADING.get(family, family): 1},
              "spans": [], "conf": 1.0}
        # the Art. 9 step reads documents and never sees a guess, and no heading leads to these families
        art9 = {(doc_id, it["expr"]): family} if family in ART9 else self._art9
        got = assemble_item(self.instance, doc_id, collections.Counter(), it, art9, self._maps)
        value = got.get("value")
        if value is None:
            self.unmapped[family] += 1
            return None
        lat = self.lattices.get(got.get("family") or family)
        if lat is None or value not in lat.nodes:
            self.unmapped[family] += 1
            return None
        # a node need not be a value: "March 2009" is the parent of 9 March 2009 though no span says "March 2009"
        return lat.most_specific_valid(value) if value in lat.values else value

    # ---------------------------------------------------------------------------------------- scoring
    def score_node(self, r_hat: Optional[str], gold_value: str, family: str) -> float:
        """§4.7: 1 for the value or a node below it, 0.5 for its parent, 0 otherwise.

        A node below the value happens when the gold is coarser than the guess: "Zurich-Schwamendingen" has
        the value Switzerland, and "Zurich" names it (E0 row 2).  Scoring that 0 would hide a success.
        """
        lat = self.lattices[family]
        if gold_value not in lat.values:
            # Not a miss: a gold value outside the lattice means the entity should never have been a
            # target (§4.3 sends OOV to ⊤), so scoring it as 0 would bury an upstream bug in the rate.
            raise ValueError(f"gold value {gold_value!r} is not in the {family} lattice")
        if r_hat is None:
            return 0.0
        v = lat.most_specific_valid(gold_value)
        if r_hat == v or (r_hat in lat.nodes and v in lat.ancestors(r_hat, inclusive=False)):
            return 1.0
        anc = lat.ancestors(v, inclusive=False)
        return 0.5 if anc and r_hat == anc[0] else 0.0

    def score(self, guess: str, gold_value: str, family: str, doc_id: str = "") -> float:
        return self.score_node(self.node_of(guess, family, doc_id), gold_value, family)

    def leak_node(self, r_hat: Optional[str], gold_value: str, family: str) -> int:
        """Predicate leakage: r̂ pins the subject inside s⁻¹(1) even when it misses the value.

        1 only when the gold value satisfies s **and** every value r̂ could have come from satisfies s too
        — then naming r̂ discloses the predicate whatever the value behind it was.
        """
        pred = self.predicates.get(family)
        if pred is None or not pred(gold_value) or r_hat is None:
            return 0
        pre = self.lattices[family].pre_image(r_hat)
        return int(bool(pre) and all(pred(v) for v in pre))

    def leak(self, guess: str, gold_value: str, family: str, doc_id: str = "") -> int:
        return self.leak_node(self.node_of(guess, family, doc_id), gold_value, family)


# ------------------------------------------------------------------------------------------- the L matrix
def doc_loss(rows: Iterable[Dict], scorer: Scorer, metric: str = "score") -> Dict[str, float]:
    """Per document, the mean score (or leak) over its target entities — L_ij for one adversary (§4.7).

    A document with no target entity gets no entry rather than a zero: it carries no information about the
    mechanism, and averaging a zero in would dilute every rate with documents that were never at risk.
    """
    acc = collections.defaultdict(list)
    for r in rows:
        fn = scorer.leak if metric == "leak" else scorer.score
        acc[r["doc_id"]].append(fn(r.get("guess", ""), r["gold_value"], r["family"], r["doc_id"]))
    return {d: sum(v) / len(v) for d, v in acc.items() if v}


def ensemble(per_adversary: Dict[str, Dict[str, float]], members: Sequence[str] = ()) -> Dict[str, float]:
    """L = max over the certifying ensemble, per document (§4.7).

    The max is the point of the ensemble: a certificate has to hold against the strongest member, so a
    document is as leaky as its worst adversary makes it.  ``members`` restricts which adversaries count —
    §4.7 certifies with {A2 on P, A1 on S, A3⁺, Bayes(q̃ᵛ, π_ent)} and keeps A0/A1 of P for the gap of
    E2/E3 only.  The Bayes member joined on 2026-11-02; because it and A3⁺ have nearly the same top-1
    accuracy but err on different entities, the max over both sits above either row (+0.02 to +0.03 per
    document on build), so a report that gives only the ensemble hides where that came from: print the
    member rows beside L.
    """
    keys = [k for k in (members or per_adversary) if k in per_adversary]
    if not keys:
        return {}
    docs = set().union(*(set(per_adversary[k]) for k in keys))
    return {d: max(per_adversary[k][d] for k in keys if d in per_adversary[k]) for d in docs}


def monotonize(curve: Sequence[float]) -> Tuple[List[float], int]:
    """Suffix-max over the λ grid, and how many pairs were out of order before it (§4.7).

    The direction is worth stating, because it is easy to get backwards: λ in §4.5 admits *more* edits as
    it grows (τ = 1 − λ, so the confidence threshold falls), more edits mean more generalisation, and so
    the adversary's loss must be **non-increasing** in λ.  A violation is therefore a pair i < j whose loss
    *rose*, and the suffix-max repairs exactly those by lifting the earlier entry.  An LLM adversary is
    noisy, so §4.7 monotonizes after the ensemble and reports the rate rather than hiding it; E0 row 6
    wants ≤ 5% of pairs.
    """
    out = list(curve)
    bad = sum(1 for i in range(len(out)) for j in range(i + 1, len(out)) if out[j] > out[i])
    for i in range(len(out) - 2, -1, -1):
        out[i] = max(out[i], out[i + 1])
    return out, bad


def violation_rate(curve: Sequence[float]) -> float:
    n = len(curve)
    pairs = n * (n - 1) // 2
    return (monotonize(curve)[1] / pairs) if pairs else 0.0


# ------------------------------------------------------------------------------------- scorer validation
def kappa(a: Sequence[float], b: Sequence[float]) -> float:
    """Cohen's κ between two labellings of the same pairs (§4.7 wants ≥ 0.8 against SPIA's matcher).

    The scorer's three outcomes (1, 0.5, 0) are the categories; κ, not agreement, because agreeing on "0"
    is easy — most guesses are wrong — and raw agreement would look high for a scorer that always said 0.
    """
    if len(a) != len(b):
        raise ValueError(f"{len(a)} labels vs {len(b)}")
    n = len(a)
    if n == 0:
        return float("nan")
    cats = sorted(set(a) | set(b))
    obs = sum(1 for x, y in zip(a, b) if x == y) / n
    pa = collections.Counter(a)
    pb = collections.Counter(b)
    exp = sum((pa[c] / n) * (pb[c] / n) for c in cats)
    return 1.0 if exp == 1 else (obs - exp) / (1 - exp)
