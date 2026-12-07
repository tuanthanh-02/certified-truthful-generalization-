"""Tests for rtg/data/dbbio.py (instance R2), offline: a fake raw copy and a fake Wikidata cache."""

import json

import pytest

from rtg.data import dbbio
from rtg.data.dbbio import _occurs, enrich, family_table, load_dbbio, occupation_lattice, r2_split


@pytest.fixture
def fake(tmp_path, monkeypatch):
    raw, cache = tmp_path / "raw", tmp_path / "wikidata"
    raw.mkdir()
    cache.mkdir()
    rows = {
        "train": [dict(text="Ann Lee (born 1950) is an American painter from Boston.", l1="Agent", l2="Artist",
                       l3="Painter", label="Painter", wiki_name="Ann_Lee", people="Ann Lee"),
                  dict(text="Bo Kim is a South Korean judoka. He was born in Seoul.", l1="Agent", l2="Athlete",
                       l3="Judoka", label="Judoka", wiki_name="Bo_Kim", people="Bo Kim")],
        "val": [dict(text="Cy Doe was a us senator.", l1="Agent", l2="Politician", l3="Senator",
                     label="Senator", wiki_name="Cy_Doe", people="Cy Doe")],
        "test": [],
    }
    for sp, rs in rows.items():
        (raw / f"{sp}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rs))
    (cache / "titles.json").write_text(json.dumps({"Ann_Lee": "Q1", "Bo_Kim": "Q2", "Cy_Doe": None}))
    (cache / "persons.json").write_text(json.dumps({
        "Q1": {"P21": ["Q6581072"], "P27": ["Q30"], "P19": ["Q100"], "P569": ["1950-02-01T00:00:00Z"]},
        "Q2": {"P21": ["Q6581097"], "P27": ["Q884"], "P19": ["Q8684"], "P569": ["1988-09-13T00:00:00Z"]}}))
    (cache / "entities.json").write_text(json.dumps({
        "Q6581072": {"label": ["female"]}, "Q6581097": {"label": ["male"]},
        "Q30": {"label": ["United States"], "alias": ["US"], "demonym": ["American"]},
        "Q884": {"label": ["South Korea"], "demonym": ["South Korean"]},
        "Q100": {"label": ["Boston"], "P17": ["Q30"]}, "Q8684": {"label": ["Seoul"], "P17": ["Q884"]}}))
    sealed = tmp_path / "sealed_ids.json"
    sealed.write_text(json.dumps({"ids": ["DBBIO-00001"]}))
    monkeypatch.setattr(dbbio, "SEALED_IDS", str(sealed))
    return raw, cache


def test_load_indices_follow_train_val_test_order(fake):
    raw, _ = fake
    bios = load_dbbio(raw)
    assert [(b.idx, b.split) for b in bios] == [(0, "train"), (1, "train"), (2, "val")]
    assert bios[1].doc_id == "DBBIO-00001"


def test_r2_split_excludes_the_sealed_documents_by_default(fake):
    raw, _ = fake
    bios = load_dbbio(raw)
    build, pool = r2_split(bios)
    assert [b.idx for b in build] == [0] and [b.idx for b in pool] == [2]
    build, _ = r2_split(bios, exclude_sealed=False)
    assert [b.idx for b in build] == [0, 1]


def test_occurs_is_whole_word_and_case_sensitive():
    assert _occurs("an American painter", "American")
    assert not _occurs("an Americana painter", "American")
    assert not _occurs("he was a us senator", "US")


def test_enrich_marks_stated_values(fake):
    raw, cache = fake
    bios = load_dbbio(raw)
    enrich(bios, cache)
    ann, bo, cy = bios
    assert ann.gold["SEX"][0]["value"] == "female"
    assert ann.gold["CITIZENSHIP"][0]["stated"]                      # via the demonym "American"
    assert ann.gold["BIRTHPLACE"][0] == {"value": "Boston", "qid": "Q100", "country": ["United States"],
                                         "stated": True, "surface": ["Boston"]}
    assert ann.gold["CITIZENSHIP"][0]["surface"] == ["American"]
    assert ann.gold["OCCUPATION"][0]["surface"] == ["painter"]
    assert ann.gold["BIRTH_DECADE"] == [{"value": "1950s", "year": "1950", "qid": None, "stated": True,
                                         "surface": ["1950"]}]
    assert not bo.gold["BIRTH_DECADE"][0]["stated"]                  # 1988 not in the text
    assert bo.gold["CITIZENSHIP"][0]["stated"] and bo.gold["BIRTHPLACE"][0]["stated"]
    assert cy.qid is None and cy.gold["SEX"] == [] and cy.gold["OCCUPATION"][0]["value"] == "Senator"
    rows = {r["family"]: r for r in family_table(bios)}
    assert rows["OCCUPATION"]["stated"] == 3 and rows["CITIZENSHIP"]["stated"] == 2


def test_occupation_lattice_is_l3_l2_root(fake):
    raw, _ = fake
    lat = occupation_lattice(load_dbbio(raw))
    assert lat.ancestors("Painter") == ["Painter", "Artist", "a person"]
    assert lat.height == 2
