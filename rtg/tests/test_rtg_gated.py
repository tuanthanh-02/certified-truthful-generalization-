"""The RTG LP over the released node (``solve_rtg(kernel=...)``), for a renderer whose gate backs off."""

import pytest

from rtg.lattice import Lattice
from rtg.rtg import Mechanism, released_channel, solve_rtg


def lat():
    """top → mid → {a, b}, and mid is a value of its own — the shape of LOC (a country above its cities)."""
    nodes = ["top", "mid", "a", "b"]
    parent = {"top": None, "mid": "top", "a": "mid", "b": "mid"}
    values = ["mid", "a", "b"]
    valid = set()
    for v in values:
        cur = v
        while cur is not None:
            valid.add((cur, v))
            cur = parent[cur]
    return Lattice(values=values, nodes=nodes, parent=parent, valid=valid)


PRIOR = {"mid": 0.4, "a": 0.3, "b": 0.3}
# the LOC failure in miniature: "mid" released as itself is always entailed, released above a or b never is
KERNEL = {("mid", True): {"mid": 1.0}, ("mid", False): {"top": 1.0}}


def test_an_identity_kernel_changes_nothing():
    L = lat()
    plain = solve_rtg(L, PRIOR, 0.5)
    ident = {r: {r: 1.0} for r in L.nodes}
    gated = solve_rtg(L, PRIOR, 0.5, kernel=ident)
    assert gated.info["gated"] and not plain.info["gated"]
    assert gated.info["objective"] == pytest.approx(plain.info["objective"], abs=1e-9)


def test_released_channel_composes_q_with_the_kernel():
    q = {"mid": {"mid": 1.0}, "a": {"mid": 0.5, "a": 0.5}, "b": {"top": 1.0}}
    qt = released_channel(q, KERNEL)
    assert qt["mid"] == {"mid": 1.0}
    assert qt["a"] == pytest.approx({"top": 0.5, "a": 0.5})
    assert qt["b"] == {"top": 1.0}


def test_the_plain_lp_breaks_rho_on_the_released_node_and_the_gated_one_does_not():
    L = lat()
    rho = 0.5
    plain = solve_rtg(L, PRIOR, rho)
    assert plain.info["check"]["value_posterior"] <= 1e-7          # fine on the channel it was solved on
    released = Mechanism(L, PRIOR, released_channel(plain.q, KERNEL))
    assert released.check_constraints(rho)["value_posterior"] > 1e-3   # but not on what the text shows

    gated = solve_rtg(L, PRIOR, rho, kernel=KERNEL)
    assert gated.status == "ok"
    assert gated.info["check"]["value_posterior"] <= 1e-7          # the check is of the released channel
    for v in L.values:
        assert sum(gated.q[v].values()) == pytest.approx(1.0)       # q is still a sampling distribution
    rel = released_channel(gated.q, KERNEL)
    for r in L.nodes:
        post = Mechanism(L, PRIOR, rel).posterior(r)
        if post:
            assert max(post.values()) <= rho + 1e-7


def test_the_gated_objective_charges_the_node_that_is_released():
    """Sampling a node the gate refuses is paid for where it ends: the gated optimum cannot be cheaper."""
    L = lat()
    plain = solve_rtg(L, PRIOR, 0.5)
    gated = solve_rtg(L, PRIOR, 0.5, kernel=KERNEL)
    assert gated.info["objective"] >= plain.info["objective"] - 1e-9


def test_a_value_row_binds_the_lp_where_the_identity_split_would_not():
    """Both cities sample mid and neither is released as itself, but the gate only ever passes b: the
    realised posterior at mid is then 1 for b, which the split row cannot see and the pair's row can."""
    prior = {"a": 0.45, "b": 0.45, "mid": 0.10}
    split = {"mid": {"mid": 0.5, "top": 0.5}, ("mid", True): {"mid": 1.0}, ("mid", False): {"mid": 0.5, "top": 0.5}}
    pairs = {**split, ("mid", "a"): {"top": 1.0}, ("mid", "b"): {"mid": 1.0}}
    q = solve_rtg(lat(), prior, 0.6, kernel=pairs).q
    m = Mechanism(lat(), prior, released_channel(q, pairs))
    assert max(m.posterior("mid").values()) <= 0.6 + 1e-6
