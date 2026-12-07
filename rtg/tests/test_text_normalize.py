"""Tests for rtg/text/candidates.py and rtg/text/normalize.py: rules on real reference data (GeoNames, Wikidata,
M49 — skipped if absent), model tasks with a fake client, assembly."""

import json
import os
import sys
import types
from collections import Counter

import pytest


from rtg.text import normalize as N  # noqa: E402
from rtg.text.candidates import doc_candidates  # noqa: E402

HAS_GEO = os.path.exists(os.path.join(os.path.dirname(N.__file__), "..", "..", "data", "geo", "raw", "cities1000.txt"))
TEXT = "Mr K., a Turkish national of Kurdish origin, member of the PKK, was beaten in Diyarbakır on 3 May 1999."


def test_candidates_votes_spans_and_strictness():
    runs = {r: {"d": {"headings": {"Nationality": {"pairs": [["a Turkish national", "x"]]},
                                   "Affiliation": {"pairs": [["the PKK", "a group"]] if r < 3 else []},
                                   "Health": {"pairs": [["a severe beating of the man", "x"]]}}}} for r in range(6)}
    items = {it["expr"]: it for it in doc_candidates(runs, "d", TEXT)}
    assert items["a Turkish national"]["conf"] == 1.0 and items["the PKK"]["conf"] == 0.5
    assert items["the PKK"]["spans"] == [[TEXT.index("the PKK"), TEXT.index("the PKK") + 7]]
    assert "a severe beating of the man" not in items            # only an n-gram would locate it


@pytest.mark.skipif(not HAS_GEO, reason="geo reference data not downloaded")
def test_rules_country_place_date():
    assert N.resolve_country("a Turkish national") == "TUR" and N.resolve_country("of Kurdish origin") is None
    assert N.resolve_place("Diyarbakır", N.doc_countries(TEXT))[1] == "TUR"
    assert N.resolve_place("Georgia", N.doc_countries(""))[0] == "country:GEO"
    assert N.date_value("born on 3 May 1962") == "day:1962-05-03" and N.date_value("aged 25") is None


class FakeClient:
    def __init__(self):
        self.calls = []

    def ask(self, prompt, sch, max_tokens):
        self.calls.append(prompt)
        keys = sch["required"]
        enum = sch["properties"]["1"]["enum"]
        if "special categories" in prompt:                      # art9
            out = {}
            for k in keys:
                line = next(l for l in prompt.splitlines() if l.startswith(f"{k}. "))
                expr = line.split('"')[1]                           # the expression, not its context snippet
                out[k] = "POLITICS" if "PKK" in expr else "ETHNIC" if "Kurdish" in expr else "NONE"
            return out
        return {k: enum[0] for k in keys}                       # map: first code


@pytest.mark.skipif(not HAS_GEO, reason="geo reference data not downloaded")
def test_art9_map_assemble_with_fake_client(tmp_path):
    runs = {r: {"d": {"headings": {"Nationality": {"pairs": [["a Turkish national", "x"]]},
                                   "Ethnic origin": {"pairs": [["of Kurdish origin", "x"]]},
                                   "Affiliation": {"pairs": [["the PKK", "a group"]]},
                                   "Location": {"pairs": [["Diyarbakır", "a city"]]},
                                   "Date": {"pairs": [["3 May 1999", "1999"]]}}}} for r in range(6)}
    docs = [{"doc_id": "d", "items": doc_candidates(runs, "d", TEXT)}]
    client = FakeClient()
    N.run_art9(docs, {"d": TEXT}, client, N.cache_for(tmp_path, "art9"), workers=1)
    assert len(client.calls) == 1 and TEXT in client.calls[0]
    N.run_art9(docs, {"d": TEXT}, client, N.cache_for(tmp_path, "art9"), workers=1)
    assert len(client.calls) == 1                               # cached
    art9 = N.load_art9(N.cache_for(tmp_path, "art9"))
    tasks = N.map_tasks("r1-build", docs, art9)
    assert "the PKK" not in tasks.get("ORG", [])                 # POLITICS: no organisation-type mapping
    for t, ex in tasks.items():
        N.run_map(t, ex, client, N.cache_for(tmp_path, t), workers=1)
    path = N.assemble("r1-build", docs, {"d": TEXT}, tmp_path)
    got = {it["expr"]: it for it in json.loads(path.read_text())["items"]}
    assert got["the PKK"]["family"] == "POLITICS" and got["of Kurdish origin"]["family"] == "ETHNIC"
    assert got["a Turkish national"]["family"] == "NATIONALITY" and got["a Turkish national"]["value"] == "country:TUR"
    assert got["Diyarbakır"]["family"] == "LOC" and got["Diyarbakır"]["country"] == "TUR"
    assert got["3 May 1999"] == {**got["3 May 1999"], "family": "DATETIME", "value": "day:1999-05-03"}


def test_schema_forces_one_label_per_item():
    s = N.schema(3, ["A", "B"])
    assert s["required"] == ["1", "2", "3"] and s["additionalProperties"] is False
    assert s["properties"]["2"]["enum"] == ["A", "B"]


def test_cache_reads_back_only_answers_under_the_same_prompt(tmp_path, monkeypatch):
    c = N.cache_for(tmp_path, "art9")
    c.put("d#0#x", {"x": "NONE"})
    assert N.cache_for(tmp_path, "art9").data == {"d#0#x": {"x": "NONE"}}
    monkeypatch.setattr(N, "ART9_PROMPT", N.ART9_PROMPT + " ")
    assert N.cache_for(tmp_path, "art9").data == {}              # edited prompt → asked again
    assert N.prompt_fp("ORG") != N.prompt_fp("ISCO")


@pytest.mark.skipif(not HAS_GEO, reason="geo reference data not downloaded")
def test_reroute_asks_each_kind_in_turn_and_assembles_by_the_first_fit():
    """The walk ends: every expression either fits a kind or runs out of them.  ANSWERS stands in for the
    model — everything is OOV except a court, a lawyer and one place's country."""
    def item(expr, heading):
        return {"expr": expr, "spans": [[0, 1]], "headings": {heading: 6}}

    ANSWERS = {("ORG", "Kraków Regional Court"): "court", ("ISCO", "lawyer"): "26", ("GEO", "Sundborn"): "SWE"}
    items = [item("Kraków Regional Court", "Position"), item("the applicant", "Nationality"),
             item("Sundborn", "Location"), item("Kraków", "Location"), item("a lawyer", "Occupation"),
             item("the investigating judge", "Nationality")]
    docs = [{"doc_id": "d", "items": items}]
    maps, asked = {}, 0
    for _ in range(len(N.MAP_TASKS) + 2):                 # the walk must stop well inside this many rounds
        tasks = N.map_tasks("r1-build", docs, {}, maps)
        if not tasks:
            break
        for task, exprs in tasks.items():
            for e in exprs:
                asked += 1
                maps.setdefault(task, {})[N.map_key(task, e)] = ANSWERS.get((task, e), "OOV")
    else:
        raise AssertionError("map_tasks never ran out of questions")
    assert ("ISCO", "investigating judge") in {(t, e) for t in maps for e in ["investigating judge"]
                                               if N.map_key(t, e) in maps[t]}   # asked, under [Nationality]
    got = {it["expr"]: N.assemble_item("r1-build", "d", Counter(), it, {}, maps) for it in items}
    assert got["Kraków Regional Court"]["value"] == "orgtype:court" and got["Kraków Regional Court"]["family"] == "ORG"
    assert got["a lawyer"] == {**got["a lawyer"], "family": "OCCUPATION", "value": "isco:26"}
    assert got["Kraków"]["family"] == "LOC" and got["Kraków"]["country"] == "POL"      # a rule, never asked
    assert got["Sundborn"] == {**got["Sundborn"], "family": "LOC", "value": "country:SWE", "how": "model"}
    assert got["the applicant"]["family"] == "BASE" and got["the applicant"]["how"] == "fits no family"


@pytest.mark.skipif(not HAS_GEO, reason="geo reference data not downloaded")
def test_every_heading_eventually_asks_about_an_occupation_and_an_organisation():
    """An occupation under [Nationality] used to fall through to BASE (build review 2026-10-30)."""
    for fam, kinds in N.REROUTE.items():
        assert {"isco", "org"} <= set(kinds), fam
    item = {"expr": "the investigating judge", "spans": [[0, 1]], "headings": {"Nationality": 4}}
    maps = {"ORG": {N.map_key("ORG", "the investigating judge"): "OOV"},
            "ISCO": {N.map_key("ISCO", "the investigating judge"): "26"}}
    got = N.assemble_item("r1-build", "d", Counter(), item, {}, maps)
    assert got["family"] == "OCCUPATION" and got["value"] == "isco:26"


@pytest.mark.skipif(not HAS_GEO, reason="geo reference data not downloaded")
def test_map_key_merges_determiners_and_places_drop_parentheses():
    assert N.map_key("ORG", "the Supreme Administrative Court") == N.map_key("ORG", "Supreme Administrative Court")
    e = "the A League of Their Own"                  # the key of what is sent must be the key looked up
    assert N.map_key("DBPEDIA", N._DET.sub("", e)) == N.map_key("DBPEDIA", e)
    assert N.resolve_place("Pozuelo de Alarcón (Madrid)", Counter())[1] == "ESP"


@pytest.mark.skipif(not HAS_GEO, reason="geo reference data not downloaded")
def test_strict_country_rule_and_icd_levels():
    assert N.resolve_country("the Polish Government", loose=False) is None          # → asked as an organisation
    assert N.resolve_country("the Polish Government") == "POL"
    assert N.resolve_country("six Turkish nationals", loose=False) == "TUR"
    assert N.resolve_place("the Turkish Embassy", Counter(), loose=False) is None
    assert len(N.map_labels("ICD")) == 297 and len(N.map_labels("ICDCH")) == 22
    assert "Authors, Journalists and Linguists" in dict(N.map_labels("ISCO"))["26"]


@pytest.mark.skipif(not HAS_GEO, reason="geo reference data not downloaded")
def test_a_geonames_name_needs_the_document_or_a_population_behind_it():
    """Build review 2026-10-30: GeoNames holds small places named Court, Chamber and Council."""
    for e in ("District Court", "the Chamber", "the Council", "the Constitution"):
        assert N.resolve_place(e, Counter(), loose=False) is None
    assert N.resolve_place("the Chamber", Counter(), loose=True) is not None      # R2 keeps the loose rule
    assert N.resolve_place("Diyarbakır", Counter({"TUR": 3}), loose=False)[1] == "TUR"
    assert N.resolve_place("Strasbourg", Counter(), loose=False)[1] == "FRA"      # big enough on its own
    assert N.resolve_place("the city of Munich", Counter(), loose=False)[1] == "DEU"
    assert N.resolve_place("the Turkish national", Counter(), loose=False) is None   # a nationality, not a place


def test_isco_post_checks():
    """Build review 2026-10-30: judges with senior officials, police with clerks, persons' names mapped."""
    assert N.isco_fix("a judge", "11") == "26" and N.isco_fix("the investigating judge", "26") == "26"
    assert N.isco_fix("President of the Second Section", "11") == "26"
    assert N.isco_fix("police officers", "44") == "54"
    assert N.isco_fix("Ms C. Power, Foreign and Commonwealth Office", "26") == "OOV"
    for e, c in (("President of the Diet", "11"), ("a Home Secretary", "11"), ("a lawyer", "26")):
        assert N.isco_fix(e, c) == c                                   # not a court, left alone


def test_isco_post_checks_of_e0_row_2():
    """Health (22) was the model's stray answer for the law and for ministers; 22 now needs a health word."""
    assert N.isco_fix("a lawyer practising in Bursa", "22") == "26"
    assert N.isco_fix("a military judge", "22") == "26" and N.isco_fix("a district prosecutor", "14") == "26"
    assert N.isco_fix("the applicant's solicitor", "24") == "26"
    assert N.isco_fix("President of the First Section", "22") == "26"
    assert N.isco_fix("a minister", "22") == "11"
    assert N.isco_fix("labour court", "22") == "OOV"
    assert N.isco_fix("a doctor", "22") == "22" and N.isco_fix("a coroner", "22") == "22"


def test_isco_post_checks_of_e0_row_4():
    """Build review 2026-11-02: senior offices landed in clerical and manager groups, and spans that are not
    jobs at all (a document, a kinship term, a clause) were given an occupation."""
    assert N.isco_fix("Ambassador", "26") == "11"
    assert N.isco_fix("Secretary to the Commission", "41") == "11"
    assert N.isco_fix("the Chief Constable", "14") == "54"
    assert N.isco_fix("a Chief probation officer", "12") == "26"
    assert N.isco_fix("a private expert opinion", "26") == "OOV"
    assert N.isco_fix("a board of directors", "12") == "OOV"
    assert N.isco_fix("the applicant's mother applied", "NIW") == "OOV"
    assert N.isco_fix("the Office of the Regional Governor", "11") == "OOV"   # a body, not the job of its head
    # the head word decides, so an occupation behind a kinship term or a body survives
    assert N.isco_fix("the applicant's lawyer", "26") == "26"
    assert N.isco_fix("Barrister-at-Law", "26") == "26"                      # not filed under "law"
    assert N.isco_fix("a director of the management board", "11") == "11"    # a director, not a board
    assert N.isco_fix("a head of human resources", "12") == "12"
    assert N.icd_fix("ill-treatment", "CH19", None) == "CH19"                # not a "treatment"
    assert N.icd_fix("medical treatment", "CH21", None) == "CH21"
    assert N.isco_fix("a member of the supervisory board", "12") == "12"
    assert N.isco_fix("a Legal Adviser, Ministry of Housing and Planning", "26") == "26"   # an adviser, not a ministry
    assert N.isco_fix("Military Court of Cassation", "02") == "OOV"                        # a court, not a job
    assert N._head("a Legal Adviser, Ministry of Housing") == "adviser"
    assert N._head("a director of the management board") == "director"
    assert N._head("Barrister-at-Law") == "barrister-at-law"
    assert N.isco_fix("a legal services ombudsman", "26") == "26"      # a legal professional, not a senior office
    assert N.isco_fix("a primary school mathematics teacher", "23") == "23"


def test_icd_post_checks_of_e0_row_4():
    """Build review 2026-11-02: every HEALTH error was a procedure, a bare symptom, self-harm or a body site."""
    assert N.icd_fix("a chest drain", "CH10", "J90-J94") == "CH21"          # a procedure, not a lung disease
    assert N.icd_fix("pain in the shoulders", "CH13", "M60-M79") == "R50-R69"
    assert N.icd_fix("severe headaches", "CH6", "G40-G47") == "R50-R69"
    assert N.icd_fix("suicide attempt", "CH5", "F30-F39") == "CH19"
    assert N.icd_fix("the yellow mark around the right toe", "CH12", "L80-L99") == "CH19"
    # the site the block covers must be the site the span names, and two sites have no single block
    assert N.icd_fix("an ecchymosed area below the left scapular region", "CH19", "S30-S39") == "CH19"
    assert N.icd_fix("old wounds on both wrists and ankles", "CH19", "S60-S69") == "CH19"
    assert N.icd_fix("two bruises on the front of the right shoulder", "CH19", "S40-S49") == "S40-S49"
    # a diagnosis keeps its block even when a symptom word is in the span
    assert N.icd_fix("a painful congenital heart defect", "CH17", "Q20-Q28") == "Q20-Q28"
    assert N.icd_fix("a scar", "CH12", "L80-L99") == "L80-L99"              # a scar is a skin condition
    assert N.icd_fix("a medical examination", "CH21", "Z00-Z13") == "Z00-Z13"


def test_icd_post_checks_of_e0_row_4_round_2():
    """2026-11-10, measuring the round-1 fixes on a fresh sample found two of them wrong."""
    # a procedure word inside an injury span must not move it from the injury chapter to care
    assert N.icd_fix("a bullet entry hole in the stitched wound in the chest area", "CH19", None) == "CH19"
    assert N.icd_fix("regular dressing of the wound", "CH19", None) == "CH19"
    assert N.icd_fix("a jaw operation", "CH21", None) == "CH21"          # no injury word: still care
    # a named specialist is a clinician, so the span is a contact and not that organ's disease
    assert N.icd_fix("an urologist", "CH14", "N30-N39") == "care:provider"
    assert N.icd_fix("a cardiologist", "CH9", None) == "care:provider"
    assert N.icd_fix("a general practitioner", "CH21", None) == "care:provider"


def test_icd_sites_reads_the_body_parts_named():
    assert N.icd_sites("both wrists and ankles") == {"S60-S69", "S90-S99"}
    assert N.icd_sites("the left scapular region") == {"S20-S29"}
    assert N.icd_sites("a mental disorder") == set()


def test_an_institution_word_beats_a_heading_that_maps_to_nothing():
    """E0 row 4: a named body under a heading with no family fell to BASE, so its span was never touched and
    the original stayed in the text — outside the certificate rather than merely coarse."""
    maps = {"ORG": {N.map_key("ORG", "Latvian authorities"): "other public body",
                    N.map_key("ORG", "Legacy Support Unit"): "other public body"}}
    for e in ("the Latvian authorities", "the Legacy Support Unit"):
        got = N.assemble_item("r1-build", "d1", Counter(), {"expr": e, "headings": {"Name": 1}, "spans": [],
                                                            "conf": 1.0}, {}, maps)
        assert got["family"] == "ORG" and got["value"] == "orgtype:other public body"
    # a person's name is not an organisation, however many institution words trail behind it
    person = N.assemble_item("r1-build", "d1", Counter(),
                             {"expr": "Mr H. Tichy, Head of the Department at the Ministry", "spans": [],
                              "headings": {"Name": 1}, "conf": 1.0}, {},
                             {"ORG": {N.map_key("ORG", "Mr H. Tichy, Head of the Department at the Ministry"):
                                      "ministry or central government"}})
    assert person["family"] == "BASE"
    # "section 12 of the Act" is lower case and stays BASE; the capital is what marks a body
    act = N.assemble_item("r1-build", "d1", Counter(), {"expr": "section 12 of the Act", "spans": [],
                                                        "headings": {"Name": 1}, "conf": 1.0}, {}, {})
    assert act["family"] == "BASE"


def test_the_institution_route_asks_only_about_names_not_clauses():
    """2026-11-09: the route was about to send 186 expressions to the mapping model, most of them clauses
    beginning with a court's name.  Typing one makes the clause an ORG entity and the renderer would replace
    the whole clause with "a court"."""
    assert N.institution_like("the Latvian authorities")
    assert N.institution_like("Bocholt Chamber")
    assert N.institution_like("Court of Cassation (First Civil Division)")
    # a clause, caught by the renderer's own noun-phrase test
    assert not N.institution_like("Ankara State Security Court ordered the applicant's release")
    assert not N.institution_like("a court which was composed of three civilian judges")
    # too long to be a name: a citation or a sentence fragment
    assert not N.institution_like("Section 52 (1) of Law no. 298 on Elections and the Electoral Register")
    assert not N.institution_like("Mr H. Tichy, Head of the Department at the Ministry")   # a person
    assert not N.institution_like("section 12 of the Act")                                 # lower case


def test_a_nationality_word_beats_a_heading_that_maps_to_nothing():
    got = N.assemble_item("r1-build", "d1", Counter(), {"expr": "a Swedish national", "spans": [],
                                                        "headings": {"Name": 1}, "conf": 1.0}, {}, {})
    assert got["family"] == "NATIONALITY" and got["value"] == "country:SWE"


def test_a_cache_reads_the_fingerprints_declared_the_same_prompt(tmp_path):
    p = tmp_path / "c.jsonl"
    p.write_text('{"key": "a", "answer": "1", "fp": "old"}\n{"key": "b", "answer": "2", "fp": "new"}\n'
                 '{"key": "c", "answer": "3", "fp": "stale"}\n', encoding="utf-8")
    assert N.Cache(p, "new").data == {"b": "2"}
    assert N.Cache(p, "new", ("old",)).data == {"a": "1", "b": "2"}


def test_a_demonym_shared_with_a_territory_goes_to_the_country():
    """Wikidata gives "French" to the French Southern Lands as well, and that item came first."""
    assert N.resolve_country("a French national") == "FRA"
    assert N.resolve_country("three French nationals", loose=False) == "FRA"
    assert N.resolve_country("British") == "GBR"


def test_health_is_asked_in_two_steps_and_backs_off_to_the_chapter():
    item = {"expr": "bruises", "spans": [[0, 1]], "headings": {"Health": 6}}
    docs = [{"doc_id": "d", "items": [item]}]
    art9 = {("d", "bruises"): "HEALTH"}
    assert N.map_tasks("r1-build", docs, art9, {}) == {"ICDCH": ["bruises"]}      # the chapter first
    maps = {"ICDCH": {N.map_key("ICDCH", "bruises"): "CH19"}}
    assert N.map_tasks("r1-build", docs, art9, maps) == {"ICD": ["bruises"]}      # then a block in it
    assert N.assemble_item("r1-build", "d", Counter(), item, art9, maps)["value"] == "icd:CH19"
    maps["ICD"] = {N.map_key("ICD", "bruises"): "S00-S09"}
    assert N.map_tasks("r1-build", docs, art9, maps) == {}
    assert N.assemble_item("r1-build", "d", Counter(), item, art9, maps)["value"] == "icd:S00-S09"
    for ch, want in (("ANY", "icd:ANY"), ("OOV", None)):
        m = {"ICDCH": {N.map_key("ICDCH", "bruises"): ch}}
        assert N.assemble_item("r1-build", "d", Counter(), item, art9, m)["value"] == want
        assert N.map_tasks("r1-build", docs, art9, m) == {}                       # no second question
    choices = N.icd_block_labels("CH19")
    assert choices[0][0] == "CH19" and "S00-S09" in [c for c, _ in choices]


def test_icd_post_checks():
    """Build review 2026-10-30: the chapter question misplaced injuries and examinations; CH21's blocks are
    statuses a judgment cannot establish."""
    assert N.icd_fix("a 2 x 2 cm graze", "CH12", "L80-L99") == "CH19"       # an injury, not a skin disease
    assert N.icd_fix("injuries to his mouth", "CH10", None) == "CH19"
    assert N.icd_fix("a dark brown ecchymosis", "CH19", "S20-S29") == "S20-S29"   # chapter right, block kept
    assert N.icd_fix("an orthopaedic examination", "CH13", None) == "CH21"
    assert N.icd_fix("the psychiatric clinic", "CH5", None) == "care:provider"  # an institution, not a disorder
    assert N.icd_fix("consult ear, nose and throat specialists", "CH9", None) == "care:provider"
    assert N.icd_fix("mental illness", "CH5", None) == "CH5"                    # no institution word
    assert N.icd_fix("a pharmaceutical treatment", "CH21", "Z77-Z99") == "CH21"   # a status, not established
    assert N.icd_fix("medical reports", "CH21", "Z00-Z13") == "care:document"     # a document, not a contact
    assert N.icd_fix("prostate cancer", "CH2", "C60-C63") == "C60-C63"
    assert N.icd_fix("his illness", "ANY", None) == "ANY"
    assert N.icd_fix("the 1974 proceedings", "OOV", None) is None


def test_a_health_care_artefact_leaves_the_icd_tree_and_a_real_contact_does_not():
    """The 2026-11-11 split: the Z codes were carrying things no ICD phrase can describe truthfully.

    ``icd_fix`` was right that a hospital is not a disease, and wrong that it is therefore "a contact with
    health services".  The audit measured 280 of icd:CH21's 376 edits = 74% as artefacts — drug names,
    institutions, documents, disability findings — and because CH21 was HEALTH's heaviest value it also set
    ρ_min, so the defect reached every HEALTH number.  Artefacts now go to the ``care:*`` branch.

    Both directions matter.  A span that names a genuine encounter must *stay* in the Z codes, or the fix
    would empty the branch of the things the Z phrase does describe.
    """
    # artefacts leave
    assert N.icd_fix("Alimta", "CH21", None) == "care:ANY"        # a brand name has no regular signal
    assert N.icd_fix("a mild analgesic", "CH21", None) == "care:ANY"
    assert N.icd_fix("Geneva Cantonal Hospital", "CH21", None) == "care:provider"
    assert N.icd_fix("a gynaecologist", "CH21", None) == "care:provider"
    assert N.icd_fix("the medical certificate", "CH21", None) == "care:document"
    assert N.icd_fix("an invalidity pension", "CH21", None) == "care:disability"
    assert N.icd_fix("100% unfit for work", "CH21", None) == "care:disability"
    # genuine contacts stay
    assert N.icd_fix("a medical examination", "CH21", "Z00-Z13") == "Z00-Z13"
    assert N.icd_fix("dental treatment", "CH21", None) == "CH21"
    assert N.icd_fix("several operations", "CH21", None) == "CH21"
    assert N.icd_fix("remained hospitalised until 15 July 1991", "CH21", None) == "CH21"
    # and a condition is never touched by any of this, whatever words it contains
    assert N.icd_fix("an intellectual disability", "CH5", "F70-F79") == "F70-F79"
    assert N.icd_fix("mental illness", "CH5", None) == "CH5"


def test_the_care_kinds_are_the_ones_the_lattice_knows():
    """A kind the normalizer can emit but the lattice has no phrase for would render as nothing."""
    from rtg.lattices_r1 import CARE_PHRASE, CARE_TOP

    assert set(N.CARE_KINDS) == set(CARE_PHRASE)
    assert CARE_TOP in N.CARE_KINDS
    for kind in N.CARE_KINDS:
        assert CARE_PHRASE[kind].strip()


def test_the_normalizer_cache_refuses_answers_from_a_different_model(tmp_path):
    """The prompt fingerprint covers what the model was *shown*, not which model answered.

    Build was normalised with qwen2.5-32b (experiments/gpu/normalize.sh pins it).  Before 2026-11-11 a
    pool run under a different --model would have been written into the same cache with no error and no
    trace, which would make the out-of-sample test partly a comparison of two models.
    """
    f = tmp_path / "llm_art9.jsonl"
    a = N.Cache(f, fp="abc", model="qwen2.5-32b")
    a.check_model()                                     # empty file: nothing to clash with
    a.put("k1", {"x": 1})

    same = N.Cache(f, fp="abc", model="qwen2.5-32b")
    same.check_model()                                  # same model: fine
    assert same.data["k1"] == {"x": 1}

    other = N.Cache(f, fp="abc", model="llama-3.1-70b")
    with pytest.raises(SystemExit) as e:
        other.check_model()
    assert "qwen2.5-32b" in str(e.value) and "llama-3.1-70b" in str(e.value)


def test_the_model_is_written_into_each_cache_row(tmp_path):
    import json as _json

    f = tmp_path / "llm_map_ORG.jsonl"
    c = N.Cache(f, fp="zzz", model="qwen2.5-32b")
    c.put("k", "answer")
    row = _json.loads(f.read_text(encoding="utf-8").splitlines()[0])
    assert row["model"] == "qwen2.5-32b" and row["fp"] == "zzz"


def test_an_old_row_without_a_model_does_not_block_a_run(tmp_path):
    """The build caches predate this field, so a missing model must read as 'unknown', not as a clash."""
    import json as _json

    f = tmp_path / "llm_art9.jsonl"
    f.write_text(_json.dumps({"key": "k", "answer": 1, "fp": "abc"}) + "\n", encoding="utf-8")
    c = N.Cache(f, fp="abc", model="qwen2.5-32b")
    c.check_model()
    assert c.data["k"] == 1


# ------------------------------------------------------------------------------------------------------
# A server with a shorter context window than the build's silently changes which documents can be asked
# about: on 2026-11-12 MAX_LEN=8192 made vLLM answer 400 for the 12 longest pool judgments, and the run
# died after 2.5 h of GPU with 29 chunks missing.  The window is now read off /v1/models up front.
# ------------------------------------------------------------------------------------------------------
class _FakeModels:
    def __init__(self, card):
        self._card = card

    def list(self):
        return types.SimpleNamespace(data=[self._card] if self._card is not None else [])


def _patch_openai(monkeypatch, card):
    import rtg.text.normalize as mod

    class _FakeOpenAI:
        def __init__(self, **kw):
            self.models = _FakeModels(card)

    monkeypatch.setitem(sys.modules, "openai", types.SimpleNamespace(OpenAI=_FakeOpenAI))
    return mod


def test_check_server_max_len_accepts_the_build_window(monkeypatch):
    card = types.SimpleNamespace(id="qwen2.5-32b", max_model_len=16384)
    mod = _patch_openai(monkeypatch, card)
    assert mod.check_server_max_len("http://x/v1", "qwen2.5-32b") == 16384


def test_check_server_max_len_refuses_a_shorter_window(monkeypatch):
    card = types.SimpleNamespace(id="qwen2.5-32b", max_model_len=8192)
    mod = _patch_openai(monkeypatch, card)
    with pytest.raises(SystemExit) as e:
        mod.check_server_max_len("http://x/v1", "qwen2.5-32b")
    assert "8192" in str(e.value) and "16384" in str(e.value)


def test_check_server_max_len_reads_the_vllm_extra_field(monkeypatch):
    # The OpenAI schema has no max_model_len, so pydantic parks vLLM's value in model_extra.
    card = types.SimpleNamespace(id="qwen2.5-32b", model_extra={"max_model_len": 8192})
    mod = _patch_openai(monkeypatch, card)
    with pytest.raises(SystemExit):
        mod.check_server_max_len("http://x/v1", "qwen2.5-32b")


def test_check_server_max_len_passes_when_unadvertised(monkeypatch):
    mod = _patch_openai(monkeypatch, types.SimpleNamespace(id="qwen2.5-32b"))
    assert mod.check_server_max_len("http://x/v1", "qwen2.5-32b") == 0
