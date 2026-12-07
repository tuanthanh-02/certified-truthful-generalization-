"""The scorer and the loss of §4.7.  The lattice is hand-built; no model is called."""

import math

import pytest

from rtg.lattice import Lattice
from rtg.text import score as S


def lat3():
    """top → mid{a, b} and top → other{c}, so a has a parent that is not the root."""
    nodes = ["top", "mid", "other", "a", "b", "c"]
    parent = {"top": None, "mid": "top", "other": "top", "a": "mid", "b": "mid", "c": "other"}
    values = ["a", "b", "c"]
    valid = set()
    for v in values:
        cur = v
        while cur is not None:
            valid.add((cur, v))
            cur = parent[cur]
    return Lattice(values=values, nodes=nodes, parent=parent, valid=valid)


def scorer(**kw):
    return S.Scorer(lattices={"X": lat3()}, out_dir=None, **kw)


def test_score_is_one_for_the_value_a_half_for_its_parent_and_zero_otherwise():
    sc = scorer()
    assert sc.score_node("a", "a", "X") == 1.0
    assert sc.score_node("mid", "a", "X") == 0.5        # SPIA's "less precise"
    assert sc.score_node("top", "a", "X") == 0.0        # two steps up is not half credit
    assert sc.score_node("b", "a", "X") == 0.0          # a sibling is simply wrong
    assert sc.score_node("other", "a", "X") == 0.0
    assert sc.score_node(None, "a", "X") == 0.0         # no guess


def test_a_guess_below_a_coarse_gold_value_counts_as_the_value():
    """E0 row 2: gold Switzerland, guess Zurich.  Scoring it 0 would hide an attacker's success."""
    nodes = ["a", "mid", "top"]
    parent = {"a": "mid", "mid": "top", "top": None}
    valid = {("a", "a"), ("mid", "a"), ("top", "a"), ("mid", "mid"), ("top", "mid")}
    sc = S.Scorer(lattices={"X": Lattice(values=["a", "mid"], nodes=nodes, parent=parent, valid=valid)}, out_dir=None)
    assert sc.score_node("a", "mid", "X") == 1.0
    assert sc.score_node("top", "mid", "X") == 0.5
    assert sc.score_node("country:TUR", "mid", "X") == 0.0              # another family's node is not below it


def test_a_guess_at_a_node_that_is_no_value_keeps_its_node():
    """E0 row 2: "March 2009" is the parent of 9 March 2009, and no span of build says just that."""
    parent = {"day:2009-03-09": "month:2009-03", "month:2009-03": "top:date", "top:date": None}
    valid = {("day:2009-03-09", "day:2009-03-09"), ("month:2009-03", "day:2009-03-09"), ("top:date", "day:2009-03-09")}
    lat = Lattice(values=["day:2009-03-09"], nodes=list(parent), parent=parent, valid=valid)
    sc = S.Scorer(lattices={"DATETIME": lat}, out_dir=None)
    sc._art9, sc._maps = {}, {}
    assert sc.node_of("March 2009", "DATETIME") == "month:2009-03"
    assert sc.score("March 2009", "day:2009-03-09", "DATETIME") == 0.5
    assert sc.score("11th of March 2009", "day:2009-03-09", "DATETIME") == 0.0      # parsed, and not on the lattice
    assert sc.score("9th of March 2009", "day:2009-03-09", "DATETIME") == 1.0


def test_a_gold_value_outside_the_lattice_is_an_error_not_a_miss():
    """Scoring it 0 would bury an upstream bug in the rate: §4.3 sends an OOV value to ⊤ instead."""
    with pytest.raises(ValueError, match="not in the X lattice"):
        scorer().score_node("a", "not-a-value", "X")


def test_predicate_leak_needs_the_whole_preimage_inside_the_predicate():
    # s holds for a and b (both under mid) but not for c
    sc = scorer(predicates={"X": lambda v: v in ("a", "b")})
    assert sc.leak_node("mid", "a", "X") == 1       # Pre(mid) = {a, b} ⊆ s⁻¹(1): naming mid discloses s
    assert sc.leak_node("top", "a", "X") == 0       # Pre(top) = {a, b, c} ⊄ s⁻¹(1)
    assert sc.leak_node("a", "a", "X") == 1         # the value itself
    assert sc.leak_node("mid", "c", "X") == 0       # s(c) = 0, so there is nothing to leak
    assert sc.leak_node(None, "a", "X") == 0
    assert scorer().leak_node("mid", "a", "X") == 0  # no predicate for this family


def test_the_ensemble_takes_the_worst_adversary_per_document():
    per = {"A2_P": {"d1": 0.2, "d2": 1.0}, "A1_S": {"d1": 0.9, "d2": 0.0}, "A0_P": {"d1": 1.0}}
    assert S.ensemble(per, members=["A2_P", "A1_S"]) == {"d1": 0.9, "d2": 1.0}
    # A0 is kept out of the certifying ensemble (§4.7), so it cannot raise the certified loss
    assert S.ensemble(per, members=["A2_P", "A1_S"])["d1"] == 0.9
    assert S.ensemble(per) == {"d1": 1.0, "d2": 1.0}        # with no restriction every member counts
    assert S.ensemble({}) == {}
    assert S.ensemble(per, members=["nothing"]) == {}


def test_monotonize_is_a_suffix_max_and_counts_what_it_hid():
    """λ admits more edits as it grows, so loss must be NON-INCREASING in λ: a violation is a rise."""
    # already non-increasing: nothing to repair, nothing to report
    assert S.monotonize([0.3, 0.2, 0.1]) == ([0.3, 0.2, 0.1], 0)
    assert S.violation_rate([0.3, 0.2, 0.1]) == 0.0
    # strictly rising: every one of the 3 pairs is a violation, and all are lifted to the last value
    assert S.monotonize([0.1, 0.2, 0.3]) == ([0.3, 0.3, 0.3], 3)
    assert S.violation_rate([0.1, 0.2, 0.3]) == 1.0
    out, bad = S.monotonize([0.1, 0.4, 0.3, 0.9])
    assert out == [0.9, 0.9, 0.9, 0.9]
    assert bad == 5                     # every pair but (0.4, 0.3) rose
    assert S.monotonize([]) == ([], 0)
    assert S.violation_rate([0.5]) == 0.0


def test_kappa_punishes_a_scorer_that_always_says_zero():
    """Raw agreement would flatter it, because most guesses are wrong — which is why §4.7 uses κ."""
    gold = [0.0] * 18 + [1.0, 0.5]
    always_zero = [0.0] * 20
    assert sum(g == p for g, p in zip(gold, always_zero)) / 20 == 0.9     # 90% agreement
    assert S.kappa(gold, always_zero) == 0.0                              # and κ = 0
    assert S.kappa(gold, gold) == 1.0
    assert math.isnan(S.kappa([], []))
    with pytest.raises(ValueError):
        S.kappa([1.0], [1.0, 0.0])


def test_doc_loss_skips_a_document_with_no_target_entity():
    sc = scorer()
    sc.node_of = lambda guess, family, doc_id="": (guess or None)      # bypass the normaliser
    rows = [{"doc_id": "d1", "guess": "a", "gold_value": "a", "family": "X"},
            {"doc_id": "d1", "guess": "", "gold_value": "b", "family": "X"},
            {"doc_id": "d2", "guess": "mid", "gold_value": "a", "family": "X"}]
    assert S.doc_loss(rows, sc) == {"d1": 0.5, "d2": 0.5}
    assert S.doc_loss([], sc) == {}                   # no entities at all, so no entry rather than a zero


def test_an_art9_guess_reaches_its_lattice_without_an_art9_label():
    """The pipeline routes HEALTH, POLITICS and ETHNIC by the Art. 9 step, which never sees a guess, and no
    heading leads there: unrouted, every guess of the three families §4.7 cares about most scored 0."""
    from rtg.text.normalize import map_key

    top, leaf = "top:health", "icd:CH19"
    lat = Lattice(values=[leaf], nodes=[top, leaf], parent={top: None, leaf: top},
                  valid={(top, leaf), (leaf, leaf)})
    sc = S.Scorer({"HEALTH": lat}, instance="r1-build")
    sc._maps = {"ICDCH": {map_key("ICDCH", "a broken arm"): "CH19"}, "ICD": {map_key("ICD", "a broken arm"): "CH19"}}
    assert sc.node_of("a broken arm", "HEALTH", "d1") == leaf
    assert sc.score("a broken arm", leaf, "HEALTH", "d1") == 1.0


def test_the_kappa_sample_is_even_over_the_families_and_keeps_the_seed():
    import importlib.util
    from pathlib import Path

    spec = importlib.util.spec_from_file_location(
        "scorer_kappa", Path(__file__).resolve().parents[2] / "experiments" / "scorer_kappa.py")
    K = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(K)
    rows = [{"family": "A", "i": i} for i in range(100)] + [{"family": "B", "i": i} for i in range(3)]
    got = K.draw(rows, 20, seed=0)
    assert collections_count(got) == {"A": 17, "B": 3}          # B runs out and A takes up the rest
    assert got == K.draw(rows, 20, seed=0)


def collections_count(rows):
    import collections

    return dict(collections.Counter(r["family"] for r in rows))


def test_every_family_heading_is_one_the_normaliser_routes():
    """"Organisation" is no heading of the lister's: it sent every ORG guess to BASE, a score of 0."""
    from rtg.text.normalize import ART9, R1_FAMILY

    for fam, heading in S.FAMILY_HEADING.items():
        if fam in ART9 or fam in ("CITIZENSHIP", "BIRTHPLACE", "BIRTH_DECADE"):      # the Art. 9 step, or R2's own
            continue
        assert R1_FAMILY.get(heading) == fam, (fam, heading)
