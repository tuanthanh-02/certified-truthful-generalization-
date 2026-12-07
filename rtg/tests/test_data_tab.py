"""Tests for rtg/data/tab.py (instance R1): family rules, annotator choice, alignment, splits."""

import os

import pytest

from rtg.data.tab import (TAB_FILES, _parse, entity_recall, load_tab, locate, pool_splits, r1_ids, surface_masked,
                         tab_family, tab_root)

HAS_TAB = (tab_root() / TAB_FILES[-1]).exists()

TEXT = "Mr X, a Kurdish journalist from Istanbul, was treated for bruises in Istanbul in 1999."


def _m(i, start, end, etype, ident="QUASI", conf="NOT_CONFIDENTIAL", eid=None):
    return {"entity_mention_id": f"m{i}", "entity_id": eid or f"e{i}", "start_offset": start, "end_offset": end,
            "span_text": TEXT[start:end], "entity_type": etype, "identifier_type": ident, "confidential_status": conf}


def _record():
    k, ist1, ist2 = TEXT.index("Kurdish"), TEXT.index("Istanbul"), TEXT.rindex("Istanbul")
    b, y = TEXT.index("bruises"), TEXT.index("1999")
    mentions = [
        _m(0, 0, 4, "PERSON", ident="DIRECT"),
        _m(1, k, k + 7, "DEM", conf="ETHNIC"),
        _m(2, ist1, ist1 + 8, "LOC", eid="loc"),
        _m(3, ist2, ist2 + 8, "LOC", eid="loc"),
        _m(4, b, b + 7, "MISC", ident="NO_MASK", conf="HEALTH"),
        _m(5, y, y + 4, "DATETIME", ident="NO_MASK"),
    ]
    # annotator "b" comes first in the file, "a" first in sorted order: "a" must be used
    return {"doc_id": "d1", "text": TEXT,
            "annotations": {"b": {"entity_mentions": mentions[:1]}, "a": {"entity_mentions": mentions}}}


def test_family_rules():
    assert tab_family({"confidential_status": "HEALTH", "identifier_type": "NO_MASK", "entity_type": "MISC"}) == "HEALTH"
    assert tab_family({"confidential_status": "NOT_CONFIDENTIAL", "identifier_type": "NO_MASK",
                       "entity_type": "LOC"}) is None
    assert tab_family({"confidential_status": "NOT_CONFIDENTIAL", "identifier_type": "DIRECT",
                       "entity_type": "PERSON"}) is None
    assert tab_family({"confidential_status": "NOT_CONFIDENTIAL", "identifier_type": "QUASI",
                       "entity_type": "ORG"}) == "ORG"


def test_parse_uses_sorted_annotator_and_groups_entities():
    doc = _parse(_record(), "B", "echr_test.json")
    assert doc.annotator == "a"
    assert doc.families() == {"ETHNIC", "LOC", "HEALTH"}       # PERSON not a family, NO_MASK date dropped
    (loc,) = doc.entities_of("LOC")
    assert loc.value == "Istanbul" and len(loc.mentions) == 2


def test_locate_and_entity_recall():
    doc = _parse(_record(), "B", "echr_test.json")
    spans = locate(TEXT, ["Istanbul", "bruises", "  "])
    assert len(spans) == 3
    rec = entity_recall(doc, spans)
    assert rec["LOC"] == (1, 1) and rec["HEALTH"] == (1, 1) and rec["ETHNIC"] == (0, 1)
    assert entity_recall(doc, locate(TEXT, ["kurdish"], ignore_case=True), ["ETHNIC"]) == {"ETHNIC": (1, 1)}


def test_surface_masked_counts_mentions():
    doc = _parse(_record(), "B", "echr_test.json")
    anon = TEXT.replace("Istanbul", "a city", 1)              # second mention survives
    out = surface_masked(doc, anon)
    assert out["LOC"] == (0, 2)
    assert surface_masked(doc, TEXT.replace("Istanbul", "a city"))["LOC"] == (2, 2)


def test_pool_splits_are_halves_and_deterministic():
    ids = [f"d{i}" for i in range(11)]
    splits = pool_splits(ids, n_splits=5)
    assert splits == pool_splits(list(reversed(ids)), n_splits=5)
    for cal, test in splits:
        assert len(cal) == 5 and len(test) == 6 and not set(cal) & set(test) and set(cal) | set(test) == set(ids)
    assert len({tuple(c) for c, _ in splits}) > 1


@pytest.mark.skipif(not HAS_TAB, reason="no TAB checkout (experiments/fetch_data.sh)")
def test_load_tab_roles_and_counts():
    docs = load_tab()
    build, pool = r1_ids(docs)
    # 2026-11-11: build is role A restricted to echr_train.json (400 -> 326) and pool now drops the
    # 88 echr_dev.json documents it had been carrying (868 -> 780).  Before that the 326-document build
    # existed only as a written-out normalized.jsonl that no code could rebuild.
    assert len(docs) == 1268 and len(build) == 326 and len(pool) == 780
    assert not any(docs[i].tab_file == "echr_dev.json" for i in build + pool), (
        "echr_dev.json overlaps 21 documents with the sealed role C and must appear in neither split")
    assert {docs[i].tab_file for i in build} == {"echr_train.json"}
    assert not set(build) & set(pool)
    assert sum(1 for i in pool for e in docs[i].entities_of("HEALTH")) == 820   # 855 before the echr_dev drop
