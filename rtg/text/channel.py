"""The realised channel: q* composed with the truthful gate (docs/experiments.md §4.7, decided 2026-10-30).

The LP solves for q*(r | v), but q* is not what runs.  ``render_document`` samples r from q*, and then the
NLI gate may refuse r and walk it up to its parent, and on to ⊤.  So the released node is r' = G(r), and
what an attacker inverts is the composed channel

    q̃(r' | v) = Σ_r q*(r | v) · B(r' | r)

where B is the gate's back-off kernel.  The back-off is not independent of the value — the gate refuses
the phrases NLI dislikes, and those belong to particular values (ORG on build: 2 925 back-offs, mostly
courts going to ⊤) — so q̃ carries information q* does not, and a certificate computed on q* does not bind
the mechanism that ran.  Measured on build, ρ = 0.5: a learned inverter beat the exact Bayes adversary on
q* by 0.200 on the released nodes, and tied it to the third decimal on the sampled ones.

This module estimates B from a render and composes it, so the exact quantities (max P(v | r), the Bayes
member of the ensemble) are computed for the mechanism that actually released the text.

**The unit is the entity, not the mention.**  Common random numbers draw r once per (document, family,
value), so seven mentions of one date are one draw, not seven; counting mentions made ORG's posterior at ⊤
look like 0.571 when it is 0.242 (ORG has 5.72 mentions per draw).  And an entity's mentions can be
released at different nodes, because the gate judges each sentence separately — the attacker sees all of
them, so an entity's released node is the **finest** among its mentions.  That is also what §4.7 means by
an "entity": L is an average over entities.

**B depends on the value, so it is kept per (r, v) where the data allows.**  Pooling over the values that
sampled r assumes the gate judges the node's phrase, and it does not: on build "a public authority" is
refused for 95.9% of courts and 14.3% of prosecution services, against a pooled 60.5%.  Pooled, the Bayes
adversary reads ORG at 0.244 where a learned inverter reads 0.360; with B(r' | r, v) both read 0.360 on
held-out documents.  A pair seen a few times is shrunk towards the identity-split row.

**The kernel an optimiser is given must come from a sweep, not from a render.**  A render only shows the
pairs its own q sampled, and a kernel estimated from one is silent elsewhere, which an LP reads as a free
node.  On build, ρ = 0.5, the first gate-aware LP moved 34% of LOC's entities onto pairs the kernel had
never seen, 117 of them onto region nodes no entity had sampled, and 91.6% of those were refused to ⊤: LOC
at ⊤ rose from 0.44 to 0.57 where the model promised a fall.  The gate is deterministic for an (entity,
node), so there is nothing to estimate: ``sweep_q`` forces every entity to each level of its chain in turn
and ``sweep_entities`` reads the result, which no choice of q can leave a hole in.

    from rtg.text.channel import entities, backoff_kernel, realised_channel
    ents = entities(edits_path, lattices)
    B = backoff_kernel(ents, docs=train)
    q_tilde = realised_channel(q_star[fam], B[fam], lattices[fam])
"""

from __future__ import annotations

import collections
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from ..lattice import Lattice

REDACTED = "(redacted)"
SHRINK = 5.0        # pseudo-counts of a (r, v) row towards its identity-split row


@dataclass(frozen=True)
class Entity:
    """One CRN draw: a value of a family in a document, and what the text released for it."""

    family: str
    doc_id: str
    value: str
    sampled: str        # first_node: the draw from q*
    released: str       # the finest node the gate let through, over all the entity's mentions
    mentions: int
    released_all: Tuple[str, ...] = ()   # every mention's released node, for an attacker who reads them all


def depth(lat: Lattice, node: str) -> int:
    return len(lat.ancestors(node))


def entities(path, lattices: Dict[str, Lattice]):
    """Entities of a render's edit file, plus counts of what had to be set aside.

    Returns (entities, report).  ``report`` counts edits whose sampled node differs between mentions of one
    entity (which CRN rules out, so a non-zero count is a bug upstream) and released nodes that are not on
    the chain above the sampled one (which the gate rules out).
    """
    groups: Dict = collections.defaultdict(list)
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        d = json.loads(line)
        for e in d["edits"]:
            fam, lat = e["family"], lattices.get(e["family"])
            if lat is None or e["node"] == REDACTED or not e.get("value") or e["value"] not in lat.values:
                continue
            if e["node"] not in lat.nodes or (e.get("first_node") or "") not in lat.nodes:
                continue
            groups[(fam, d["doc_id"], e["value"])].append((e["first_node"], e["node"]))
    out: List[Entity] = []
    report = collections.Counter()
    for (fam, doc_id, value), ms in groups.items():
        lat = lattices[fam]
        sampled = {s for s, _r in ms}
        if len(sampled) > 1:
            report["sampled node differs across mentions"] += 1
        s0 = ms[0][0]
        chain = set(lat.ancestors(s0))
        released = [r for _s, r in ms if r in chain]
        report["released node off the sampled chain"] += len(ms) - len(released)
        if not released:
            continue
        out.append(Entity(fam, doc_id, value, s0, max(released, key=lambda r: depth(lat, r)), len(ms),
                          tuple(sorted(released))))
    return out, report


def backoff_kernel(ents: Iterable[Entity], docs: Optional[Sequence[str]] = None, identity: bool = True,
                   value: bool = False, shrink: float = SHRINK):
    """B[family][key][r'] = P(released r' | sampled r), counted per entity.

    Keys are the sampled node r (pooled over values) and, with ``identity``, also (r, r == v).  The split
    is the one the gate actually makes: a node released *as itself* ("Turkey" for Turkey) is entailed by
    construction, while a node released *above* its value ("Turkey" for Diyarbakır) needs world knowledge
    NLI does not have and is refused far more often.  The motivating case, build ρ = 0.5: LOC's
    ``country:TUR`` realised a posterior of 0.67 for Turkey while a pooled kernel predicted 0.32 — the gate
    lets "Turkey" through for Turkey and refuses it for Turkish cities, so it filters the cities out.
    ``realised_channel`` uses the split key where it was observed and the pooled one where it was not.

    ``value`` (needs ``identity``) adds a key (r, v) per observed pair, shrunk ``shrink`` pseudo-counts towards
    its (r, r == v) row, so a pair seen once does not become a certainty.
    """
    keep = set(docs) if docs is not None else None
    counts: Dict = collections.defaultdict(lambda: collections.defaultdict(collections.Counter))
    pairs: Dict = collections.defaultdict(lambda: collections.defaultdict(collections.Counter))
    for e in ents:
        if keep is None or e.doc_id in keep:
            counts[e.family][e.sampled][e.released] += 1
            if identity:
                counts[e.family][(e.sampled, e.value == e.sampled)][e.released] += 1
            if value:
                pairs[e.family][(e.sampled, e.value)][e.released] += 1
    out = {fam: {k: {r2: n / sum(c.values()) for r2, n in c.items()} for k, c in by.items()}
           for fam, by in counts.items()}
    for fam, by in pairs.items():
        for (r, v), c in by.items():
            n, base = sum(c.values()), out[fam][(r, r == v)]
            row = {r2: (c[r2] + shrink * base.get(r2, 0.0)) / (n + shrink) for r2 in set(c) | set(base)}
            out[fam][(r, v)] = {r2: p for r2, p in row.items() if p > 0}
    return out


def realised_channel(q: Dict[str, Dict[str, float]], kernel: Dict[str, Dict[str, float]],
                     lat: Lattice) -> Dict[str, Dict[str, float]]:
    """q̃(r' | v) = Σ_r q(r | v) B(r' | r, v).

    A node no entity sampled in the fitting documents has no evidence of back-off, so it keeps itself
    (B = identity there).  That is fair for describing a q that was already chosen, and unsafe for choosing
    one, which is why the LP takes its kernel from a sweep (see the module docstring).
    """
    out: Dict[str, Dict[str, float]] = {}
    for v, row in q.items():
        acc: Dict[str, float] = collections.defaultdict(float)
        for r, p in row.items():
            if p <= 0:
                continue
            row_k = kernel.get((r, v)) or kernel.get((r, r == v)) or kernel.get(r) or {r: 1.0}
            for r2, b in row_k.items():
                acc[r2] += p * b
        out[v] = dict(acc)
    return out


def sweep_q(lat: Lattice, k: int) -> Dict[str, Dict[str, float]]:
    """The channel that sends every value to the k-th node of its chain (0 = itself), clamped at ⊤."""
    out = {}
    for v in lat.values:
        chain = sorted(lat.ancestors(v), key=lambda n: -depth(lat, n))
        out[v] = {chain[min(k, len(chain) - 1)]: 1.0}
    return out


def sweep_levels(lattices: Dict[str, Lattice]) -> int:
    """How many forced renders cover every node below ⊤ of every value."""
    return max(depth(lat, v) for lat in lattices.values() for v in lat.values) - 1


def sweep_entities(render_dir, lattices: Dict[str, Lattice]) -> List[Entity]:
    """Every (entity, node) the sweep of ``render_dir`` forced; empty when no sweep has been run."""
    out: List[Entity] = []
    for path in sorted((Path(render_dir) / "sweep").glob("edits.k*.jsonl")):
        out += entities(path, lattices)[0]
    return out


def posterior(q: Dict[str, Dict[str, float]], prior: Dict[str, float], r: str) -> Dict[str, float]:
    """P(v | r) ∝ π(v) q(r | v)."""
    w = {v: prior.get(v, 0.0) * q.get(v, {}).get(r, 0.0) for v in q}
    z = sum(w.values())
    return {v: x / z for v, x in w.items()} if z > 0 else {}


def bayes_top1(q, prior, r: str) -> Optional[str]:
    post = posterior(q, prior, r)
    return max(post, key=lambda v: (post[v], v)) if post else None


def max_posterior(q, prior, lat: Lattice) -> Dict[str, float]:
    """max_v P(v | r) for every node r that can be released — the exact quantity the certificate is about."""
    out = {}
    for r in lat.nodes:
        post = posterior(q, prior, r)
        if post:
            out[r] = max(post.values())
    return out


def kernel_to_json(kernels: Dict) -> Dict:
    """{family: {"pooled": {r: row}, "identity": {r: row}, "generalised": {r: row}, "value": {r: {v: row}}}}
    — JSON has no tuple keys."""
    out: Dict = {}
    for fam, by in kernels.items():
        d = {"pooled": {}, "identity": {}, "generalised": {}, "value": {}}
        for k, row in by.items():
            if isinstance(k, tuple) and isinstance(k[1], str):
                d["value"].setdefault(k[0], {})[k[1]] = row
            elif isinstance(k, tuple):
                d["identity" if k[1] else "generalised"][k[0]] = row
            else:
                d["pooled"][k] = row
        out[fam] = d
    return out


def kernel_from_json(d: Dict) -> Dict:
    out: Dict = {}
    for fam, parts in d.items():
        k: Dict = dict(parts.get("pooled", {}))
        k.update({(r, True): row for r, row in parts.get("identity", {}).items()})
        k.update({(r, False): row for r, row in parts.get("generalised", {}).items()})
        k.update({(r, v): row for r, by_v in parts.get("value", {}).items() for v, row in by_v.items()})
        out[fam] = k
    return out
