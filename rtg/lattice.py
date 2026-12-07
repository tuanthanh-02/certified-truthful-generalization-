"""Generalization lattice (design §2, §3.1).

A lattice L = (R, ≤) over a categorical value space V.

* ``values``  — the sensitive values v ∈ V (e.g. "ICU nurse", "asexual").
* ``nodes``   — the releasable descriptions r ∈ R.  Every value is also a node
  (the identity release "keep v as is", cost 0); the root ``top`` is valid for
  every value ("⊤", e.g. "a person" / "an attribute was removed").
* ``parent``  — tree structure; r ≤ r' iff r' is an ancestor-or-self of r.
* ``valid``   — the set of (r, v) pairs with valid(r, v) = 1, i.e. r is a *true*
  generalization of v.  Monotone: valid(r, v) and r ≤ r' ⇒ valid(r', v).
* ``cost``    — utility cost of releasing r, monotone non-decreasing along ≤.
  Default: cost(r) = level of r above the leaves (values have cost 0).

This module is deliberately pure-Python: the LP in ``rtg.py`` only needs
``values``, ``nodes``, ``valid`` and ``cost``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Set, Tuple


@dataclass
class Lattice:
    values: List[str]
    nodes: List[str]
    parent: Dict[str, Optional[str]]
    valid: Set[Tuple[str, str]]  # (node, value)
    cost: Dict[str, float] = field(default_factory=dict)

    # ------------------------------------------------------------------ basics
    def __post_init__(self) -> None:
        if len(set(self.nodes)) != len(self.nodes):
            raise ValueError("duplicate node names")
        missing = [v for v in self.values if v not in self.nodes]
        if missing:
            raise ValueError(f"every value must also be a node (identity release): {missing}")
        roots = [n for n in self.nodes if self.parent.get(n) is None]
        if len(roots) != 1:
            raise ValueError(f"lattice must have exactly one root, found {roots}")
        if not self.cost:
            self.cost = self.default_cost()
        for n in self.nodes:
            if n not in self.cost:
                raise ValueError(f"missing cost for node {n}")

    @property
    def top(self) -> str:
        return next(n for n in self.nodes if self.parent.get(n) is None)

    def ancestors(self, node: str, inclusive: bool = True) -> List[str]:
        """Chain from ``node`` up to the root (inclusive by default)."""
        out = [node] if inclusive else []
        cur = self.parent.get(node)
        while cur is not None:
            out.append(cur)
            cur = self.parent.get(cur)
        return out

    def leq(self, r: str, r2: str) -> bool:
        """r ≤ r2  ⇔  r2 is an ancestor-or-self of r."""
        return r2 in self.ancestors(r)

    def _child_index(self) -> Dict[str, List[str]]:
        """node -> its children, built once.  ``children`` used to scan every node on each call, and
        ``level`` recurses through it, so ``default_cost`` was quadratic in the lattice."""
        ix = getattr(self, "_children", None)
        if ix is None:
            ix = {n: [] for n in self.nodes}
            for n in self.nodes:
                par = self.parent.get(n)
                if par is not None and par in ix:
                    ix[par].append(n)
            object.__setattr__(self, "_children", ix)
        return ix

    def children(self, node: str) -> List[str]:
        return list(self._child_index().get(node, []))

    def level(self, node: str) -> int:
        """Height of ``node`` above the deepest leaf below it (values = 0).

        Iterative and memoised: the recursive version re-walked each subtree once per ancestor.
        """
        memo = getattr(self, "_level_memo", None)
        if memo is None:
            memo = {}
            object.__setattr__(self, "_level_memo", memo)
        if node in memo:
            return memo[node]
        ix, stack = self._child_index(), [node]
        while stack:
            cur = stack[-1]
            if cur in memo:
                stack.pop()
                continue
            kids = ix.get(cur, [])
            todo = [c for c in kids if c not in memo]
            if todo:
                stack.extend(todo)
                continue
            memo[cur] = 1 + max((memo[c] for c in kids), default=-1)
            stack.pop()
        return memo[node]

    @property
    def height(self) -> int:
        return self.level(self.top)

    def default_cost(self) -> Dict[str, float]:
        return {n: float(self.level(n)) for n in self.nodes}

    # ---------------------------------------------------------------- validity
    def is_valid(self, node: str, value: str) -> bool:
        return (node, value) in self.valid

    def valid_nodes(self, value: str) -> List[str]:
        return [r for r in self.nodes if (r, value) in self.valid]

    def pre_image(self, node: str) -> List[str]:
        """Pre(r) under validity: all values for which r is a true generalization."""
        return [v for v in self.values if (node, v) in self.valid]

    def most_specific_valid(self, value: str) -> str:
        """The valid node with minimal cost (ties → first in ``nodes`` order)."""
        cands = self.valid_nodes(value)
        if not cands:
            raise ValueError(f"no valid node for value {value}")
        return min(cands, key=lambda r: (self.cost[r], self.nodes.index(r)))

    # ------------------------------------------------------------------ checks
    def check_validity_monotone(self) -> List[str]:
        """Return a list of violations of: valid(r, v) ∧ r ≤ r' ⇒ valid(r', v)."""
        bad = []
        for (r, v) in self.valid:
            for r2 in self.ancestors(r, inclusive=False):
                if (r2, v) not in self.valid:
                    bad.append(f"valid({r},{v}) but not valid({r2},{v})")
        for v in self.values:
            if (self.top, v) not in self.valid:
                bad.append(f"top not valid for {v}")
            if (v, v) not in self.valid:
                bad.append(f"identity node not valid for {v}")
        return bad

    def check_cost_monotone(self) -> List[str]:
        bad = []
        for n in self.nodes:
            p = self.parent.get(n)
            if p is not None and self.cost[p] < self.cost[n] - 1e-12:
                bad.append(f"cost({p})={self.cost[p]} < cost({n})={self.cost[n]}")
        return bad

    def validate(self) -> None:
        errs = self.check_validity_monotone() + self.check_cost_monotone()
        if errs:
            raise ValueError("lattice invalid:\n  " + "\n  ".join(errs))

    # ---------------------------------------------------------------- builders
    @classmethod
    def from_value_paths(
        cls,
        paths: Dict[str, List[str]],
        cost: Optional[Dict[str, float]] = None,
    ) -> "Lattice":
        """Build from value → [node_1, node_2, …, root] (most specific first).

        The value itself is prepended as the identity node.  Validity is the
        whole chain (every node on the path is a true generalization).
        """
        parent: Dict[str, Optional[str]] = {}
        nodes: List[str] = []
        valid: Set[Tuple[str, str]] = set()
        values = list(paths.keys())
        for v, chain in paths.items():
            full = [v] + list(chain)
            for a, b in zip(full, full[1:]):
                if a in parent and parent[a] is not None and parent[a] != b:
                    raise ValueError(f"node {a} has two parents: {parent[a]} vs {b}")
                parent[a] = b
                if a not in nodes:
                    nodes.append(a)
            root = full[-1]
            parent.setdefault(root, None)
            if root not in nodes:
                nodes.append(root)
            for r in full:
                valid.add((r, v))
        lat = cls(values=values, nodes=nodes, parent=parent, valid=valid, cost=cost or {})
        lat.validate()
        return lat

    @classmethod
    def from_tree(cls, tree: Dict, cost: Optional[Dict[str, float]] = None) -> "Lattice":
        """Build from a nested dict ``{root: {node: {...} | [values]}}``.

        Leaves of the dict are lists of value strings.
        """
        if len(tree) != 1:
            raise ValueError("tree must have exactly one root key")
        paths: Dict[str, List[str]] = {}

        def walk(node: str, sub, chain: List[str]) -> None:
            chain_here = [node] + chain
            if isinstance(sub, dict):
                for child, s2 in sub.items():
                    walk(child, s2, chain_here)
            else:
                for v in sub:
                    paths[v] = chain_here

        (root, sub), = tree.items()
        walk(root, sub, [])
        return cls.from_value_paths(paths, cost=cost)

    # ------------------------------------------------------------------- misc
    def to_json(self) -> Dict:
        return {
            "values": self.values,
            "nodes": self.nodes,
            "parent": self.parent,
            "valid": sorted(list(p) for p in self.valid),
            "cost": self.cost,
        }

    @classmethod
    def from_json(cls, d: Dict) -> "Lattice":
        lat = cls(
            values=list(d["values"]),
            nodes=list(d["nodes"]),
            parent={k: v for k, v in d["parent"].items()},
            valid={(a, b) for a, b in d["valid"]},
            cost={k: float(v) for k, v in d["cost"].items()},
        )
        lat.validate()
        return lat
