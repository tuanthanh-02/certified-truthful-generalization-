"""The realised channel q̃ = q* ∘ gate.  Hand-built lattice and edit files; no model is called."""

import json

import pytest

from rtg.lattice import Lattice
from rtg.text import channel as C


def lat():
    """top → mid → {a, b}; top → c."""
    nodes = ["top", "mid", "a", "b", "c"]
    parent = {"top": None, "mid": "top", "a": "mid", "b": "mid", "c": "top"}
    valid = set()
    for v in ("a", "b", "c"):
        cur = v
        while cur is not None:
            valid.add((cur, v))
            cur = parent[cur]
    return Lattice(values=["a", "b", "c"], nodes=nodes, parent=parent, valid=valid)


def write(tmp_path, docs):
    p = tmp_path / "edits.jsonl"
    with open(p, "w", encoding="utf-8") as f:
        for doc_id, edits in docs:
            f.write(json.dumps({"doc_id": doc_id, "rendered": "", "edits": [
                {"family": "X", "value": v, "first_node": s, "node": r} for v, s, r in edits]}) + "\n")
    return p


def test_an_entity_is_one_draw_and_is_released_at_its_finest_mention(tmp_path):
    """Seven mentions of one value are one CRN draw; the attacker sees every mention, so the finest wins."""
    p = write(tmp_path, [("d1", [("a", "a", "top"), ("a", "a", "a"), ("a", "a", "mid")]),
                         ("d2", [("a", "a", "top")])])
    ents, report = C.entities(p, {"X": lat()})
    by_doc = {e.doc_id: e for e in ents}
    assert len(ents) == 2                                   # not 4 mentions
    assert by_doc["d1"].released == "a" and by_doc["d1"].mentions == 3
    assert by_doc["d2"].released == "top"
    assert sum(report.values()) == 0


def test_entities_reports_what_crn_and_the_gate_rule_out(tmp_path):
    p = write(tmp_path, [("d1", [("a", "a", "a"), ("a", "b", "b")]),     # two sampled nodes: a CRN bug
                         ("d2", [("a", "a", "c")])])                      # c is not above a: a gate bug
    ents, report = C.entities(p, {"X": lat()})
    assert report["sampled node differs across mentions"] == 1
    # d1's second mention ("b") is off the chain of the first draw ("a") as a consequence of the CRN
    # violation, and d2's "c" is off a's chain outright: two
    assert report["released node off the sampled chain"] == 2
    assert {e.doc_id for e in ents} == {"d1"}               # d2 has no valid release left


def test_the_kernel_is_pooled_per_sampled_node_and_counted_per_entity():
    ents = [C.Entity("X", f"d{i}", "a", "mid", "top" if i < 3 else "mid", 1) for i in range(4)] + \
           [C.Entity("X", "held", "a", "mid", "mid", 1)]
    B = C.backoff_kernel(ents, docs=[f"d{i}" for i in range(4)])
    assert B["X"]["mid"] == {"top": 0.75, "mid": 0.25}      # the held-out document is not counted


def test_the_realised_channel_composes_q_with_the_kernel():
    q = {"a": {"a": 0.5, "mid": 0.5}, "b": {"mid": 1.0}, "c": {"c": 1.0}}
    B = {"mid": {"mid": 0.4, "top": 0.6}}                   # a and c were never sampled: identity
    qt = C.realised_channel(q, B, lat())
    assert qt["a"] == pytest.approx({"a": 0.5, "mid": 0.2, "top": 0.3})
    assert qt["b"] == pytest.approx({"mid": 0.4, "top": 0.6})
    assert qt["c"] == pytest.approx({"c": 1.0})
    for row in qt.values():
        assert sum(row.values()) == pytest.approx(1.0)       # still a channel


def test_a_value_correlated_backoff_makes_top_informative():
    """The build failure in miniature: the gate refuses b's phrase, so ⊤ now points at b."""
    q = {"a": {"mid": 1.0}, "b": {"mid": 1.0}}
    prior = {"a": 0.5, "b": 0.5}
    assert C.posterior(q, prior, "top") == {}               # under q*, ⊤ is never released
    # pooled per node, a kernel cannot tell a's mid from b's mid ...
    B = {"mid": {"mid": 0.5, "top": 0.5}}
    qt = C.realised_channel(q, B, lat())
    assert C.posterior(qt, prior, "top") == pytest.approx({"a": 0.5, "b": 0.5})
    # ... which is exactly what validate() is for: if the back-off depends on the value, a learned
    # inverter will beat Bayes on this q̃, and the pooling assumption is shown to be wrong


def test_max_posterior_is_read_off_every_releasable_node():
    q = {"a": {"mid": 1.0}, "b": {"mid": 1.0}, "c": {"c": 1.0}}
    prior = {"a": 0.6, "b": 0.2, "c": 0.2}
    mp = C.max_posterior(q, prior, lat())
    assert mp["mid"] == pytest.approx(0.75)                 # 0.6 / (0.6 + 0.2)
    assert mp["c"] == pytest.approx(1.0)
    assert "top" not in mp                                   # nothing reaches ⊤ under this q
    assert C.bayes_top1(q, prior, "mid") == "a"
    assert C.bayes_top1(q, prior, "top") is None


def test_the_identity_split_kernel_sees_what_the_pooled_one_cannot():
    """The LOC case: "Turkey" passes for Turkey and is refused for a Turkish city."""
    # value mid released as itself always passes; values a, b sampled at mid are refused to top
    ents = ([C.Entity("X", f"m{i}", "mid", "mid", "mid", 1) for i in range(5)]
            + [C.Entity("X", f"a{i}", "a", "mid", "top", 1) for i in range(5)])
    pooled = C.backoff_kernel(ents, identity=False)["X"]
    split = C.backoff_kernel(ents, identity=True)["X"]
    assert pooled["mid"] == {"mid": 0.5, "top": 0.5}            # cannot tell the two apart
    assert split[("mid", True)] == {"mid": 1.0}                 # released as itself: always through
    assert split[("mid", False)] == {"top": 1.0}                # released above its value: refused
    assert split["mid"] == pooled["mid"]                        # the pooled row is kept as the fallback


def test_the_realised_channel_uses_the_split_row_where_it_exists():
    nodes = ["top", "mid", "a"]
    parent = {"top": None, "mid": "top", "a": "mid"}
    valid = {("top", "a"), ("mid", "a"), ("a", "a"), ("top", "mid"), ("mid", "mid")}
    lat2 = Lattice(values=["a", "mid"], nodes=nodes, parent=parent, valid=valid)
    q = {"a": {"mid": 1.0}, "mid": {"mid": 1.0}}
    kernel = {"mid": {"mid": 0.5, "top": 0.5}, ("mid", True): {"mid": 1.0}, ("mid", False): {"top": 1.0}}
    qt = C.realised_channel(q, kernel, lat2)
    assert qt["mid"] == {"mid": 1.0}
    assert qt["a"] == {"top": 1.0}
    # so seeing "mid" released now identifies the value exactly, which q* alone would not say
    assert C.posterior(qt, {"a": 0.5, "mid": 0.5}, "mid") == {"a": 0.0, "mid": 1.0}


def test_a_value_row_sees_what_the_identity_split_cannot():
    """The ORG case: one phrase, refused for courts and accepted for prosecutors, neither released as itself."""
    ents = ([C.Entity("X", f"a{i}", "a", "mid", "top", 1) for i in range(20)]
            + [C.Entity("X", f"b{i}", "b", "mid", "mid", 1) for i in range(20)])
    split = C.backoff_kernel(ents, identity=True, value=True, shrink=0.0)["X"]
    assert split[("mid", False)] == {"top": 0.5, "mid": 0.5}    # the split row still averages them
    assert split[("mid", "a")] == {"top": 1.0}
    assert split[("mid", "b")] == {"mid": 1.0}
    q = {"a": {"mid": 1.0}, "b": {"mid": 1.0}}
    qt = C.realised_channel(q, split, lat())
    assert C.posterior(qt, {"a": 0.5, "b": 0.5}, "mid") == {"a": 0.0, "b": 1.0}


def test_a_rare_pair_is_shrunk_and_an_unseen_one_falls_back():
    ents = ([C.Entity("X", f"a{i}", "a", "mid", "top", 1) for i in range(9)]
            + [C.Entity("X", f"b{i}", "b", "mid", "mid", 1) for i in range(9)]
            + [C.Entity("X", "c", "c", "mid", "mid", 1)])
    k = C.backoff_kernel(ents, identity=True, value=True, shrink=5.0)["X"]
    assert k[("mid", "c")]["mid"] == pytest.approx((1 + 5 * 10 / 19) / 6)      # one sighting is not a certainty
    assert sum(k[("mid", "c")].values()) == pytest.approx(1.0)
    assert ("mid", "d") not in k
    qt = C.realised_channel({"d": {"mid": 1.0}}, k, lat())
    assert qt["d"] == pytest.approx(k[("mid", False)])


def test_a_sweep_forces_each_level_of_every_chain():
    assert C.sweep_q(lat(), 0) == {"a": {"a": 1.0}, "b": {"b": 1.0}, "c": {"c": 1.0}}
    assert C.sweep_q(lat(), 1) == {"a": {"mid": 1.0}, "b": {"mid": 1.0}, "c": {"top": 1.0}}
    assert C.sweep_q(lat(), 2) == {"a": {"top": 1.0}, "b": {"top": 1.0}, "c": {"top": 1.0}}   # clamped at ⊤
    assert C.sweep_levels({"X": lat()}) == 2                                                  # a, then mid


def test_a_sweep_leaves_no_pair_for_the_lp_to_take_for_free(tmp_path):
    """The LOC failure: a kernel from a render has no row for the node its q never sampled."""
    render = write(tmp_path, [("d1", [("a", "a", "a")])])
    assert ("mid", "a") not in C.backoff_kernel(C.entities(render, {"X": lat()})[0], identity=True, value=True)["X"]
    sweep = tmp_path / "run" / "sweep"
    sweep.mkdir(parents=True)
    write(sweep, [("d1", [("a", "a", "a")])]).rename(sweep / "edits.k0.jsonl")
    write(sweep, [("d1", [("a", "mid", "top")])]).rename(sweep / "edits.k1.jsonl")
    ents = C.sweep_entities(tmp_path / "run", {"X": lat()})
    k = C.backoff_kernel(ents, identity=True, value=True, shrink=0.0)["X"]
    assert k[("mid", "a")] == {"top": 1.0}                      # known to be refused, not assumed to pass
    assert C.sweep_entities(tmp_path / "elsewhere", {"X": lat()}) == []


def test_a_kernel_survives_json():
    k = {"X": {"mid": {"mid": 0.5, "top": 0.5}, ("mid", True): {"mid": 1.0}, ("mid", False): {"top": 1.0},
               ("mid", "a"): {"top": 1.0}}}
    back = C.kernel_from_json(json.loads(json.dumps(C.kernel_to_json(k))))
    assert back == k
