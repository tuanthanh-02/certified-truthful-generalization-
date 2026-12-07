"""Tests for rtg/lattices_r1.py: render phrases, the conventions of §4.3, and the saved lattices."""

import json
from pathlib import Path

import pytest

from rtg import lattices_r1 as R
from rtg.lattices_text import OUT, load

HAS_GEO = (Path(__file__).resolve().parents[2] / "data" / "geo" / "wikidata_countries.json").exists()
BUILT = sorted(OUT.glob("r1_[hnolc]*.json"))


def item(family, value, **kw):
    return {"family": family, "expr": kw.pop("expr", "x"), "value": value, "headings": {}, **kw}


def test_the_prior_counts_entities_not_expressions():
    """Two courts named differently in one judgment are one draw of orgtype:court; §4.7's unit is the entity."""
    items = [item("ORG", "orgtype:court", doc_id="d1", expr="the Court of Appeal"),
             item("ORG", "orgtype:court", doc_id="d1", expr="the Constitutional Court"),
             item("ORG", "orgtype:court", doc_id="d2", expr="the Court of Appeal"),
             item("ORG", "orgtype:company", doc_id="d1", expr="Acme")]
    _lat, _render, prior = R.org_lattice(items)
    assert prior["orgtype:court"] == pytest.approx(2.5 / 4.0)          # (2 + ½) / (3 + 2 × ½), not 3.5 / 5


def test_the_prior_can_be_recounted_over_what_a_render_released(tmp_path):
    from rtg.lattices_text import save

    lat, render, prior = R.org_lattice([item("ORG", "orgtype:court", doc_id="d1"),
                                        item("ORG", "orgtype:company", doc_id="d1")])
    path = save("r1_org", lat, render, prior, "ORG", "test", out=tmp_path)
    edits = tmp_path / "edits.jsonl"
    edits.write_text(json.dumps({"doc_id": "d1", "edits": [
        {"family": "ORG", "value": "orgtype:court", "first_node": "orgtype:court", "node": "orgtype:court"},
        {"family": "ORG", "value": "orgtype:court", "first_node": "orgtype:court", "node": "orgtype:court"}]}) + "\n"
        + json.dumps({"doc_id": "d2", "edits": [
            {"family": "ORG", "value": "orgtype:court", "first_node": "orgtype:court", "node": "orgtype:court"},
            {"family": "ORG", "value": "orgtype:company", "first_node": "orgtype:company", "node": "orgtype:company"}]}) + "\n")
    assert R.prior_from_render(edits, out=tmp_path, alpha=0.5)["ORG"][1] == pytest.approx(2.5 / 4.0)
    lat2, render2, prior2 = load(path)
    assert lat2.values == lat.values and render2 == render and prior2["orgtype:court"] == pytest.approx(2.5 / 4.0)


def test_icd_phrases_are_singular_noun_phrases():
    assert R.icd_phrase("S00-S09", "Injuries to the head") == ("an injury to the head", "rule")
    assert R.icd_phrase("L80-L99", "Other disorders of the skin")[0] == "a disorder of the skin"
    assert R.icd_phrase("E50-E64", "Other nutritional deficiencies") == ("a nutritional deficiency", "hand")
    assert R.icd_phrase("B20", "Human immunodeficiency virus [HIV] disease")[0] == \
        "human immunodeficiency virus disease"                      # a mass noun keeps no article
    assert R.icd_phrase("ZZZ", "Wholly unseen things")[1].startswith("TITLE")
    assert R.with_article("injury to the head") == "an injury to the head"
    assert R.with_article("burn of the skin") == "a burn of the skin"
    assert R._clean("Mood [affective]") == "mood" and R._clean("Other nutritional") == "nutritional"


def test_check_distinct_rejects_two_nodes_with_one_phrase():
    lat, render, _ = R.org_lattice([item("ORG", "orgtype:court")])
    R.check_distinct("ok", lat, render)
    with pytest.raises(ValueError, match="more than one node"):
        R.check_distinct("clash", lat, {n: "the same words" for n in lat.nodes})


def test_health_any_is_the_top_and_a_chapter_level_value_is_the_chapter():
    items = [item("HEALTH", "icd:ANY"), item("HEALTH", "icd:CH19"), item("HEALTH", "icd:S00-S09"),
             item("HEALTH", "icd:T07-T88")]
    lat, render, prior, review, s = R.health_lattice(items)
    top = R.TOP["HEALTH"][0]
    assert top in lat.values and lat.parent[top] is None             # "ANY" is ⊤ itself
    # block → chapter → super-chapter → ⊤ (the super-chapter layer was added 2026-11-11, see
    # ``ICD_GROUP_OF``; before it every chapter sat under ⊤ and so had no truthful generalization but ⊤)
    assert lat.parent["icd:S00-S09"] == "icd:CH19"
    assert lat.parent["icd:CH19"] == "icd:GRPinjury"
    assert lat.parent["icd:GRPinjury"] == top
    assert "icd:T07-T88" not in lat.nodes                            # same words as its chapter → the chapter
    assert lat.cost["icd:S00-S09"] == 0 and lat.cost["icd:CH19"] == 1
    assert lat.cost["icd:GRPinjury"] == 2 and lat.cost[top] == 3
    assert render["icd:S00-S09"] == "an injury to the head"
    assert abs(sum(prior.values()) - 1) < 1e-9
    assert s["icd:S00-S09"] == 0.0                                   # the predicate is mental health
    lat2, _, _, _, s2 = R.health_lattice([item("HEALTH", "icd:F30-F39")])
    assert s2["icd:F30-F39"] == 1.0
    assert lat2.parent["icd:F30-F39"] == "icd:CH5"
    assert lat2.parent["icd:CH5"] == "icd:GRPdisease"


def test_a_grouped_health_chapter_gains_a_generalization_and_an_ungrouped_one_does_not():
    """What the super-chapter layer buys, and the exception that is deliberate.

    15 of HEALTH's 74 values — 47.2% of the prior mass — had {v, ⊤} as their only options, so any ρ < 1
    forced suppression for a reason that was a property of the lattice rather than of any mechanism.  The
    GRPdisease / GRPinjury layer fixes that for CH1–CH17 and CH19–CH20.

    CH18, CH21 and CH22 are **left ungrouped on purpose**: they were grouped at first, and the two-arm
    phrase bake-off of 2026-11-11 found every candidate phrase for that group scoring a negative margin
    (best -0.067), because what the three share is only "not a diagnosis" and every one-noun-phrase way of
    saying it is truthfully entailed by diseases and injuries as well.  A node the gate cannot tell from ⊤
    is ⊤ in a text release, so it was removed; this test pins the asymmetry so it is not "fixed" back.
    """
    # both members of a group have to be present for it to separate anything — CH20 pairs with CH19,
    # CH4 with CH5 — while CH18 and CH21 are the ungrouped pair
    grouped = ["icd:CH19", "icd:CH20", "icd:CH5", "icd:CH4"]
    ungrouped = ["icd:CH21", "icd:CH18"]
    lat, _render, _prior, _review, _s = R.health_lattice(
        [item("HEALTH", "icd:ANY")] + [item("HEALTH", c) for c in grouped + ungrouped])
    top = R.TOP["HEALTH"][0]
    n_values = len(lat.values)
    for c in grouped:
        between = [a for a in lat.ancestors(c, inclusive=False) if a != top]
        assert between, f"{c} has no generalization but the top"
        assert any(0 < len(lat.pre_image(a)) < n_values for a in between), (
            f"{c}'s only ancestor covers every value, so it separates nothing")
    for c in ungrouped:
        assert lat.parent[c] == top, f"{c} must hang straight off the top, not be regrouped"
    # each group holds at least two chapters, or it separates nothing
    assert {lat.parent[c] for c in grouped} == {"icd:GRPinjury", "icd:GRPdisease"}
    assert len(lat.pre_image("icd:GRPinjury")) > len(lat.pre_image("icd:CH19"))
    assert "icd:GRPfinding" not in lat.nodes
    # cost is absolute coarseness, so an ungrouped chapter costs the same as a grouped one
    assert lat.cost["icd:CH21"] == lat.cost["icd:CH5"] < lat.cost["icd:GRPdisease"] < lat.cost[top]


def test_occupation_not_in_work_is_its_own_branch_and_the_predicate():
    from rtg.text.taxonomies import NOT_IN_WORK

    niw = f"isco:{NOT_IN_WORK}"
    lat, render, prior, s = R.occupation_lattice([item("OCCUPATION", "isco:26"), item("OCCUPATION", niw)])
    top = R.TOP["OCCUPATION"][0]
    assert lat.parent[niw] == top and lat.parent["isco:26"] == "isco:2"
    assert s[niw] == 1.0 and s["isco:26"] == 0.0
    assert render["isco:26"] == "a legal, social or cultural professional"
    assert render[niw] == "a person not in work"


@pytest.mark.skipif(not HAS_GEO, reason="geo reference data not downloaded")
def test_a_place_named_after_its_country_is_the_country_node():
    gib = [item("LOC", "place:gn:2411585", country="GIB", name="Gibraltar"),
           item("LOC", "country:GIB")]
    lat, render, _, _ = R.geo_lattice(gib, "LOC")
    assert lat.values == ["country:GIB"] and "place:gn:2411585" not in lat.nodes
    two = [item("LOC", "place:gn:745044", country="TUR", name="Istanbul"), item("LOC", "country:TUR")]
    lat, render, _, oov = R.geo_lattice(two, "LOC")
    assert lat.parent["place:gn:745044"] == "country:TUR" and render["place:gn:745044"] == "Istanbul"
    assert lat.cost["place:gn:745044"] == 0 and lat.cost["country:TUR"] == 1 and oov == 0
    off_m49 = two + [item("LOC", "place:gn:1", country="ZZZ", name="Nowhere")]      # not in M49 → OOV → ⊤
    assert R.geo_lattice(off_m49, "LOC")[3] == 1


@pytest.mark.skipif(not BUILT, reason="run python -m rtg.lattices_r1 first")
@pytest.mark.parametrize("path", BUILT, ids=lambda p: p.stem)
def test_saved_lattice_validates_and_renders_every_node_once(path):
    lat, render, prior = load(path)
    lat.validate()
    assert set(render) == set(lat.nodes)
    assert len(set(v.strip().lower() for v in render.values())) == len(lat.nodes)   # §4.3
    assert abs(sum(prior.values()) - 1) < 1e-9 and min(prior.values()) > 0
    assert set(prior) == set(lat.values)
    assert json.loads(path.read_text())["family"]


def test_art9_tables_match_on_word_boundaries_and_prefixes():
    from rtg.text import art9_values as A

    assert A.value_of("POLITICS", "the PKK") == "the PKK"
    assert A.value_of("POLITICS", "the Kurdistan Workers' Party") == "the PKK"
    assert A.value_of("POLITICS", "the Hezbollah") == "Hizbullah"          # a prefix key: hizb*
    assert A.value_of("POLITICS", "Basque separatism") == "Basque separatism"   # the view, not the group
    assert A.value_of("POLITICS", "neo-nazis") == A.NATIONALIST
    assert A.value_of("ETHNIC", "the applicants, who are of Kurdish ethnic origin") == "Kurdish"
    assert A.value_of("ETHNIC", "Kurds") == "Kurdish"
    # a NOT keyword drops the label: the state's own organs and clubs are not the person's politics
    for e in ("the Senate", "the Federal Chancellor", "Hells Angels", "the Kurdish Human Rights Project"):
        assert A.wrong_label("POLITICS", e) or A.wrong_label("ETHNIC", e), e
        assert A.value_of("POLITICS", e) is None
    # a generic word inside a political expression must not drop it
    e = "a peaceful demonstration outside Agen Prison in support of Basque detainees"
    assert not A.wrong_label("POLITICS", e) and A.value_of("POLITICS", e) == "Basque separatism"
    assert A.value_of("POLITICS", "a secret collaborator") is None         # no value → ⊤


def test_art9_chains_and_the_banned_predicate():
    from rtg.text import art9_values as A

    assert A.chain_of("POLITICS", "the PKK") == [A.KURDISH, A.POLITICS_TOP]
    assert A.chain_of("POLITICS", A.UNION) == [A.POLITICS_TOP]             # the value is the family itself
    assert A.chain_of("ETHNIC", "Roma") == [A.MINORITY, A.ETHNIC_TOP]
    assert A.banned("the PKK") and A.banned("the IRA") and not A.banned("the CHP")
    assert A.families("ETHNIC") == {A.MINORITY}                            # build has no majority value


def test_hand_lattice_levels_and_predicate():
    items = [item("POLITICS", "the PKK"), item("POLITICS", "a trade union"),
             item("POLITICS", None), item("ETHNIC", "Kurdish")]
    lat, render, prior, oov, s = R.hand_lattice(items, "POLITICS")
    from rtg.text import art9_values as A

    assert lat.parent["the PKK"] == A.KURDISH and lat.parent[A.KURDISH] == A.POLITICS_TOP
    assert lat.parent[A.UNION] == A.POLITICS_TOP and lat.cost[A.UNION] == 1    # an inner node as a value
    assert lat.cost["the PKK"] == 0 and lat.cost[A.POLITICS_TOP] == 2
    assert s["the PKK"] == 1.0 and s[A.UNION] == 0.0
    assert oov == 1 and render["the PKK"] == "the PKK"
    el, _, _, _, es = R.hand_lattice(items, "ETHNIC")
    assert es is None and el.parent["Kurdish"] == A.MINORITY


def test_named_organisations_beat_the_word_another_family_claims():
    """Checked against 001-57851 and 001-158709 during the review of 2026-10-30."""
    from rtg.text import art9_values as A

    assert A.value_of("POLITICS", "the World Anti-Communist League") == "the World Anti-Communist League"
    assert A.value_of("POLITICS", "the nazi-oriented Swedish National Union") == "the Swedish National Union"
    assert A.chain_of("POLITICS", "the Swedish National Union") == [A.NATIONALIST, A.POLITICS_TOP]
    # a view does not name the organisation: "promoting Basque separatism" is not Iparretarrak
    assert A.value_of("POLITICS", "promoting Basque separatism") == "Basque separatism"
    assert A.value_of("POLITICS", "the Basque separatist organisation Iparretarrak") == "Iparretarrak"
    # The point here is that a *named* organisation can carry the predicate while a generic phrase
    # cannot.  Iparretarrak used to be the named example; the 2026-11-11 lookup found no public
    # instrument for it, so the flag was dropped and the example moved to one that is cited.
    assert not A.banned("Basque separatism")
    assert not A.banned("Iparretarrak") and "Iparretarrak" in A.BANNED_DROPPED
    assert A.banned("the PKK") and A.banned("the IRA")
    # spelled-out names reach the same value as the acronym
    assert A.value_of("POLITICS", "the TSİP (Socialist Workers Party of Turkey)") == "TSIP"
    assert A.value_of("POLITICS", "the Turkish Communist Party/Marxist Leninist") == "TIKKO"
    # a party name no entry knows falls to the family, not to a neighbour
    assert A.value_of("POLITICS", "a former Socialist elected representative") == A.MAINSTREAM


def test_ethnic_keeps_only_origin_not_politics_or_nationality():
    from rtg.text import art9_values as A
    from rtg.text.normalize import resolve_country

    for e in ("the Kurdish problem", "Basque detainees", "the Kurdish national struggle"):
        assert A.wrong_label("ETHNIC", e), e                  # a political matter, not the person's origin
    assert A.value_of("ETHNIC", "the oppressed Kurdish people") == "Kurdish"
    # Kosovo is in M49 by hand but absent from the Wikidata cache; plural demonyms resolve too
    assert resolve_country("Kosovar nationals", loose=False) == "XKX"
    assert resolve_country("Uzbeks", loose=False) == "UZB"


def test_every_banned_flag_is_sourced_dropped_or_still_outstanding():
    """The predicate s of POLITICS may not rest on an uncited judgement.

    Before 2026-11-11 ``banned()`` read the hand flag alone and 14 of 16 flags had no source.  Now a
    citation is part of the definition: every hand flag must be either cited in ``BANNED_SOURCE`` or
    dropped with a reason in ``BANNED_DROPPED``, and the two must not overlap.  ``banned_unsourced()`` is
    what is left — it should be empty, and this test says so loudly if a new flag is added without doing
    the lookup.
    """
    from rtg.text import art9_values as A

    flagged = {v for v, e in A.POLITICS.items() if e[2]}
    assert set(A.BANNED_SOURCE) <= flagged
    assert set(A.BANNED_DROPPED) <= flagged
    assert not set(A.BANNED_SOURCE) & set(A.BANNED_DROPPED), "a value cannot be both cited and dropped"
    assert set(A.banned_unsourced()) == flagged - set(A.BANNED_SOURCE) - set(A.BANNED_DROPPED)
    assert not A.banned_unsourced(), (
        f"these hand flags have neither a citation nor a recorded reason for dropping: "
        f"{A.banned_unsourced()}")
    # the predicate is exactly the cited set, so a dropped value is false however it was flagged
    assert {v for v in A.POLITICS if A.banned(v)} == set(A.BANNED_SOURCE)
    for v, src in A.BANNED_SOURCE.items():
        assert "2001/931" in src or "Home Office" in src or src.startswith("SECONDARY"), (
            f"{v} cites neither instrument nor declares itself secondary: {src}")
