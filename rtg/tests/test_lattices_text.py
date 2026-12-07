"""Tests for rtg/lattices_text.py: date parsing and lattice, typed costs, geography placement, JSON round trip
(offline: a fake M49 table, fake Wikidata facts and fake biographies)."""

import pytest

from rtg.data.dbbio import Bio
from rtg.lattices_text import (birthplace_lattice, citizenship_lattice, country_node, date_lattice, load, parse_date,
                               save, typed_lattice)


@pytest.mark.parametrize("s,expected", [
    ("20 March 2003", ("day", "2003-03-20")), ("on 3 May 2001", ("day", "2001-05-03")),
    ("March 20, 2003", ("day", "2003-03-20")), ("20.03.2003", ("day", "2003-03-20")),
    ("1st Sept. 1999", ("day", "1999-09-01")), ("March 2003", ("month", "2003-03")),
    ("in 1999", ("year", "1999")), ("the 1990s", ("decade", "1990s")),
    ("summer of 1988", ("year", "1988")), ("end of January 1999", ("month", "1999-01")),
    ("31 February 2001", None), ("five years", None), ("10.30 a.m.", None), ("17 August", None),
    ("Between 1987 and 1995", None), ("early 3 May 2001", None),
])
def test_parse_date(s, expected):
    assert parse_date(s) == expected


def test_date_lattice_mixed_granularity_and_costs():
    lat, render, prior, oov = date_lattice(["3 May 2001", "3 May 2001", "May 2001", "2001", "two days"])
    assert set(lat.values) == {"day:2001-05-03", "month:2001-05", "year:2001"}
    assert lat.ancestors("day:2001-05-03") == ["day:2001-05-03", "month:2001-05", "year:2001", "decade:2000s", "top:date"]
    assert [lat.cost[n] for n in lat.ancestors("day:2001-05-03")] == [0, 1, 2, 3, 4]
    assert lat.cost["year:2001"] == 2 and "year:2001" in lat.values            # a year-only value is that node
    assert render["day:2001-05-03"] == "3 May 2001" and render["decade:2000s"] == "the 2000s"
    assert oov == ["two days"]
    assert prior["day:2001-05-03"] == pytest.approx(2.5 / 5.5)


def test_the_date_lattice_from_entities_matches_the_gold_one_on_the_same_values():
    """Same chains, costs and render as the gold-built lattice; only the population counted differs."""
    from rtg.lattices_text import date_lattice_from_values

    lat, render, prior = date_lattice_from_values(
        ["day:2001-05-03", "day:2001-05-03", "month:2001-05", "year:2001", "top:date"])
    assert set(lat.values) == {"day:2001-05-03", "month:2001-05", "year:2001"}   # ⊤ is not a value
    assert lat.ancestors("day:2001-05-03") == ["day:2001-05-03", "month:2001-05", "year:2001",
                                               "decade:2000s", "top:date"]
    assert render["day:2001-05-03"] == "3 May 2001"
    assert prior["day:2001-05-03"] == pytest.approx(2.5 / 5.5)                 # one count per entity given


def test_typed_lattice_requires_a_level_for_every_node():
    with pytest.raises(ValueError):
        typed_lattice({"a": ["b"]}, {"a": 0})


M49 = {"RUS": dict(name="Russian Federation", sub="151", sub_name="Eastern Europe", region="150", region_name="Europe"),
       "FRA": dict(name="France", sub="155", sub_name="Western Europe", region="150", region_name="Europe"),
       "DNK": dict(name="Denmark", sub="154", sub_name="Northern Europe", region="150", region_name="Europe")}
COUNTRIES = {"Q159": {"iso3": "RUS", "label": ["Russia"]}, "Q142": {"iso3": "FRA", "label": ["France"]},
             "Q35": {"iso3": "DNK", "label": ["Denmark"]},
             "Q15180": {"iso3": "SUN", "label": ["Soviet Union"]},                   # PLACED_AS → RUS
             "Q756617": {"label": ["Kingdom of Denmark"]},                            # SAME_AS → DNK
             "Q99999": {"label": ["Old State"], "successor": ["Q142"]}}               # successor → FRA


def test_country_node_modern_same_as_historical():
    assert country_node("Q142", COUNTRIES, M49) == ("country:FRA", "FRA")
    assert country_node("Q756617", COUNTRIES, M49) == ("country:DNK", "DNK")
    assert country_node("Q15180", COUNTRIES, M49) == ("country:Q15180", "RUS")
    assert country_node("Q99999", COUNTRIES, M49) == ("country:Q99999", "FRA")
    assert country_node("Q404", COUNTRIES, M49) is None


def _bio(i, cit=None, place=None):
    b = Bio(i, "train", "", "Person", "Writer", "Writer", f"w{i}", f"p{i}")
    b.gold = {"CITIZENSHIP": [{"value": COUNTRIES[cit]["label"][0], "qid": cit, "stated": True}] if cit else [],
              "BIRTHPLACE": [{"value": place[1], "qid": place[0], "stated": True}] if place else []}
    return b


def test_geo_lattices_and_round_trip(tmp_path):
    bios = [_bio(0, "Q15180", ("Q649", "Moscow")), _bio(1, "Q142", ("Q90", "Paris")), _bio(2, "Q756617", ("Q142", "France"))]
    lat, render, prior, oov = citizenship_lattice(bios, COUNTRIES, M49)
    assert oov == 0 and set(lat.values) == {"country:Q15180", "country:FRA", "country:DNK"}
    assert lat.ancestors("country:Q15180") == ["country:Q15180", "sub:151", "region:150", "top:country"]
    assert render["country:Q15180"] == "Soviet Union" and render["sub:151"] == "Eastern Europe"
    ents = {"Q649": {"P17": ["Q159"]}, "Q90": {"P17": ["Q142"]}}
    lat2, render2, prior2, oov2 = birthplace_lattice(bios, COUNTRIES, M49, ents)
    assert lat2.ancestors("place:Q649")[:2] == ["place:Q649", "country:RUS"]
    assert "country:FRA" in lat2.values and lat2.leq("place:Q90", "country:FRA")   # born "in France" = the country node
    assert lat2.cost["place:Q90"] == 0 and lat2.cost["country:FRA"] == 1
    path = save("t", lat2, render2, prior2, "BIRTHPLACE", "test", out=tmp_path)
    lat3, render3, prior3 = load(path)
    assert lat3.values == lat2.values and render3 == {n: render2[n] for n in lat2.nodes} and prior3 == prior2


# ==========================================================================================================
# entry_value: entering a lattice above the leaf.
#
# The DATETIME and LOC value spaces were induced from the build split, so out of sample 32.8% of dates and
# 35.6% of places carry a value the frozen lattice has never seen.  Those used to go straight to ⊤.  The rule
# lets them enter at the finest ancestor that has a q row, and it must do that *without* touching build,
# whose figures are frozen — the last test here is that regression.
# ==========================================================================================================
import json as _json                                                        # noqa: E402
from pathlib import Path                                                    # noqa: E402

from rtg.lattices_text import entry_value                                   # noqa: E402

_NORM = Path(__file__).resolve().parents[2] / "runs" / "rtg" / "norm"
_LATS = Path(__file__).resolve().parents[2] / "experiments" / "lattices"


def test_entry_value_keeps_a_value_the_lattice_has():
    vals = {"day:2001-05-03", "month:2001-05"}
    assert entry_value("DATETIME", "day:2001-05-03", {}, vals) == "day:2001-05-03"


def test_entry_value_unseen_day_enters_at_its_month():
    vals = {"month:2008-04", "year:2008", "decade:2000s"}
    assert entry_value("DATETIME", "day:2008-04-09", {}, vals) == "month:2008-04"


def test_entry_value_falls_through_month_to_year_then_decade():
    assert entry_value("DATETIME", "day:2008-04-09", {}, {"year:2008"}) == "year:2008"
    assert entry_value("DATETIME", "day:2008-04-09", {}, {"decade:2000s"}) == "decade:2000s"


def test_entry_value_gives_up_when_no_ancestor_has_a_row():
    # ⊤ is not an entry: it carries no q row of its own, and the caller already releases ⊤ in this case.
    assert entry_value("DATETIME", "day:2008-04-09", {}, {"year:1999", "top:date"}) is None


def test_entry_value_unseen_place_enters_at_its_country():
    it = {"country": "POL"}
    assert entry_value("LOC", "place:gn:3099434", it, {"country:POL"}) == "country:POL"
    assert entry_value("LOC", "place:gn:3099434", it, {"country:TUR"}) is None
    assert entry_value("LOC", "place:gn:3099434", {}, {"country:POL"}) is None       # no country given


def test_entry_value_never_returns_the_value_it_was_given_as_an_ancestor():
    # country:POL is its own country; returning it would be a no-op dressed as a rescue.
    assert entry_value("LOC", "country:POL", {}, {"country:XXX"}) is None


def test_entry_value_has_no_rule_for_the_taxonomy_families():
    # ICD, ISCO and the ORG tree are external and closed, so an unknown value there is a genuine unknown
    # and must not be quietly coarsened.
    for fam in ("HEALTH", "ORG", "OCCUPATION", "POLITICS", "ETHNIC"):
        assert entry_value(fam, "icd:Z99", {"country": "POL"}, {"icd:ANY", "country:POL"}) is None


def test_entry_value_leaves_a_missing_value_alone():
    assert entry_value("DATETIME", None, {}, {"year:2008"}) is None
    assert entry_value("DATETIME", "", {}, {"year:2008"}) is None


@pytest.mark.skipif(not (_NORM / "r1-build" / "normalized.jsonl").exists(),
                    reason="the build normalisation has not been assembled here")
def test_the_rule_does_not_move_the_build_split():
    """Build's render is a frozen artifact, so the rule must be a no-op on it.

    Exactly one build item resolves to an ancestor: doc 001-58910's "Gibraltar", where ``geo_lattice``
    collapses the city into ``country:GIB`` (the place is named after its own country) while the item keeps
    the ``place:`` value — a disagreement between the lattice builder and the renderer that predates this
    rule.  ``render_document`` never reaches the rule for it, because ``np_shape`` redacts that span first
    ("crosses a sentence").  If this count ever moves, build's render is no longer invariant and every
    frozen figure that reads it has to be regenerated.
    """
    from rtg.lattices_text import load

    fams = {"DATETIME": "r1_date", "LOC": "r1_location", "NATIONALITY": "r1_nationality",
            "HEALTH": "r1_health", "ORG": "r1_org", "OCCUPATION": "r1_occupation",
            "POLITICS": "r1_politics", "ETHNIC": "r1_ethnic"}
    vals = {}
    for fam, name in fams.items():
        path = _LATS / f"{name}.json"
        if path.exists():
            vals[fam] = set(load(path)[2])
    moved = []
    for line in (_NORM / "r1-build" / "normalized.jsonl").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        d = _json.loads(line)
        for it in d["items"]:
            fam = it["family"]
            if fam not in vals:
                continue
            v = it.get("value")
            e = entry_value(fam, v, it, vals[fam])
            if e is not None and e != v:
                moved.append((d["doc_id"], fam, v, e))
    assert moved == [("001-58910", "LOC", "place:gn:2411585", "country:GIB")], moved
