"""Value normalisation (docs/experiments.md §4.2): (document, expression, heading) → (family, value).

Input: runs/rtg/norm/<instance>/candidates.jsonl (rtg.text.candidates).

Rules, no model:
  DATETIME     rtg.lattices_text.parse_date (also a date inside an [Age] line such as "born on 3 May 1962").
  NATIONALITY  Wikidata names, aliases and demonyms of ISO countries (data/geo/wikidata_countries.json) → country.
  LOC          a country as above, else GeoNames cities1000 + admin1 (data/geo/raw; CC BY 4.0): a name with
               several candidates goes to a country the document mentions, then to the largest population.
               A place outside both (a district, street, village) gets its country from the model (GEO).
  R2           CITIZENSHIP and BIRTHPLACE as NATIONALITY and LOC; BIRTH_DECADE from a year in an [Age] line;
               SEX from pronouns.
Model (GPU host; Qwen2.5-32B-Instruct, answers constrained by a JSON schema), cached per key in
runs/rtg/norm/<instance>/llm_<task>.jsonl under the prompt's fingerprint, so a rerun only asks what is new
or what a changed prompt covers:
  art9   R1 only: one call per document chunk, the whole judgment as context; every expression listed under an
         attribute heading gets HEALTH / POLITICS / ETHNIC / BELIEF / SEX / NONE, following TAB's annotation
         (a party or banned organisation is POLITICS, an injury or a forensic examination HEALTH), except that a
         nationality alone is not ETHNIC (it goes to NATIONALITY, §2.1).
  map    per distinct expression: ORG → organisation type, OCCUPATION → ISCO-08 sub-major group (R1) or
         DBpedia class (R2), HEALTH → ICD-10-CM block, a place outside GeoNames → its country (GEO); answers
         cached under map_key (lower case, no leading determiner); "OOV" when the expression is not of that kind, and then
         (R1) the next kind of REROUTE is asked in a further round.
Assembly (CPU): an Art. 9 label wins; otherwise the majority heading proposes a family and REROUTE tries its
kind, then the others (a court under [Position] becomes ORG); a place that fits nothing is LOC with no value
(→ ⊤), anything else that fits nothing stays BASE.  Headings that are not RTG targets (Name, Sex, Age without a
date, Relationship, Education) stay BASE and keep the lister's replacement.  A value is the most specific node
the expression is a true generalisation of.

    python -m rtg.text.normalize --instance r1-build --task art9 --base-url http://localhost:8002/v1 --model qwen2.5-32b
    python -m rtg.text.normalize --instance r1-build --task map  --base-url …
    python -m rtg.text.normalize --instance r1-build --task assemble       # CPU → normalized.jsonl
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import random
import re
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from functools import lru_cache
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from . import art9_values
from .candidates import NORM_ROOT

ROOT = Path(__file__).resolve().parents[2]
GEO = ROOT / "data" / "geo"
ART9 = ("HEALTH", "POLITICS", "ETHNIC", "BELIEF", "SEX")
ART9_SOURCE = {"Nationality", "Occupation", "Position", "Affiliation", "Education", "Relationship", "Health",
               "Political opinion", "Ethnic origin", "Religion or belief", "Sex life"}
R1_FAMILY = {"Date": "DATETIME", "Location": "LOC", "Nationality": "NATIONALITY", "Occupation": "OCCUPATION",
             "Position": "OCCUPATION", "Affiliation": "ORG"}
# The lister's headings are noisy: courts and prisons under [Location] and [Position], office holders under
# [Affiliation], "the applicant" under [Nationality].  Family from the heading → kinds tried in turn by map_tasks
# and assembly; the first that fits gives the family.  Rules (RULE_KINDS) are strict here — "the Polish
# Government" is not the nationality Polish — except "country-any", the last resort of [Nationality] ("a Turkish
# national living in Germany"); model kinds are the map tasks of the same name.
# Every list ends up asking all four kinds: an occupation under [Nationality] ("the investigating judge",
# "the applicants' counsel") fell through to BASE while its ISCO answer sat in the cache (build review 2026-10-30).
REROUTE = {"LOC": ("place", "country", "org", "isco", "geo"),
           "NATIONALITY": ("country", "place", "org", "isco", "country-any"),
           "OCCUPATION": ("isco", "org", "place"), "ORG": ("org", "isco", "place")}
RULE_KINDS = ("place", "country", "country-any")
R2_FAMILY = {"Occupation": "OCCUPATION", "Position": "OCCUPATION", "Nationality": "CITIZENSHIP",
             "Location": "BIRTHPLACE"}
CHUNK = 30          # expressions per art9 call
BATCH = 25          # expressions per map call
_DET = re.compile(r"^(?:(?:a|an|the|his|her|their|its)\s+)+", re.I)    # all of them: "the A League of …"
_COUNT = re.compile(r"^(?:\d+|one|two|three|four|five|six|seven|eight|nine|ten|several|both|many|some)\s+", re.I)
_NATIONAL = re.compile(r"\b(?:nationals?|citizens?|nationality|citizenship|origin|descent|born|national of)\b", re.I)
# A named body the lister filed under a heading that maps to no family ("Name", "Relationship", none at all)
# used to fall straight to BASE, so its value was never generalised and the original stayed in the text —
# a leak *outside* the certificate rather than a loss of utility (E0 row 4, 2026-11-02: 6 of 40 UNFIT rows
# were organisations: "the Latvian authorities", "the Legacy Support Unit", "the First Section",
# "the Commission", "Extended Economic Crimes Chamber", "Building Committee").  The head noun must be
# capitalised, which is what separates "the Second Section of the Court" from "section 12 of the Act";
# "authorities" is exempt because the corpus writes it lower-case ("the Latvian authorities").
_INSTITUTION = re.compile(r"\bauthorities\b"
                          r"|\b(?:Authority|Unit|Section|Chamber|Committee|Commission|Board|Council|Office"
                          r"|Agency|Directorate|Department|Panel|Tribunal|Bureau|Assembly|Ministry|Court"
                          r"|Service|Institute|Association|Federation|Union)\b")


# =============================================================================================== rules
# In M49 by hand (lattices_text.NOT_IN_M49) but absent from the Wikidata country cache, which asks for
# items with an ISO code (P298): Kosovo has none, so its names would resolve to nothing (build 2026-10-30).
# A demonym Wikidata gives to several countries goes to whichever item comes first, and for "French" that is the
# French Southern and Antarctic Lands (E0 row 2, 2026-10-30), so these are settled here and override the cache.
BY_HAND = {"kosovo": "XKX", "kosovar": "XKX", "kosovan": "XKX", "republic of kosovo": "XKX",
           "french": "FRA", "british": "GBR"}


@lru_cache(maxsize=1)
def country_index() -> Tuple[Dict[str, str], "re.Pattern"]:
    """(lower-cased name / alias / demonym → ISO3 in M49, one regex over all of them)."""
    from ..lattices_text import SAME_AS, m49_table

    m49 = m49_table()
    data = json.loads((GEO / "wikidata_countries.json").read_text())
    idx: Dict[str, str] = {}
    for q, c in data.items():
        iso = c.get("iso3") if c.get("iso3") in m49 else SAME_AS.get(q)
        if not iso:
            continue
        for n in c.get("label", []) + c.get("alias", []) + c.get("demonym", []):
            n = n.strip()
            if len(n) >= 3 and not n.isupper() or n in ("UK", "USA", "U.S.", "U.K."):
                idx.setdefault(n.lower(), iso)
    for n, iso in BY_HAND.items():
        if iso in m49:
            idx[n] = iso
    names = sorted(idx, key=len, reverse=True)
    rx = re.compile(r"(?<!\w)(" + "|".join(re.escape(n) for n in names) + r")(?!\w)", re.I)
    return idx, rx


def doc_countries(text: str) -> Counter:
    idx, rx = country_index()
    return Counter(idx[m.group(1).lower()] for m in rx.finditer(text))


def resolve_country(expr: str, loose: bool = True) -> Optional[str]:
    """ISO3 of the country an expression names (a nationality, a demonym, a country), else None.  Strict
    (loose=False): the expression is only that, up to nationality words and a count ("six Turkish nationals");
    loose: also a country named anywhere in it ("south-east Turkey", but also "the Polish Government")."""
    idx, rx = country_index()
    e = _DET.sub("", expr.strip()).strip(" ,.;:")
    if e.lower() in idx:
        return idx[e.lower()]
    e2 = " ".join(_NATIONAL.sub(" ", e).split()).strip(" ,.;:")
    e2 = _COUNT.sub("", re.sub(r"^(?:of|a|an|the)\s+", "", e2, flags=re.I))
    if e2.lower() in idx:
        return idx[e2.lower()]
    if e2.lower().endswith("s") and e2[:-1].lower() in idx:      # a plural demonym: "Uzbeks", "Kosovars"
        return idx[e2[:-1].lower()]
    if not loose:
        return None
    m = rx.search(e)                                     # longest name first, leftmost
    return idx[m.group(1).lower()] if m else None


@lru_cache(maxsize=1)
def place_index() -> Dict[str, List[Tuple[str, str, int, str]]]:
    """lower-cased name → [(node id, ISO2, population, display name)] over GeoNames cities1000 and admin1."""
    latin = re.compile(r"^[A-Za-zÀ-ɏ][A-Za-zÀ-ɏ'’\.\- ]*$")
    idx: Dict[str, List[Tuple[str, str, int, str]]] = {}
    with open(GEO / "raw" / "cities1000.txt", encoding="utf-8") as f:
        for line in f:
            p = line.rstrip("\n").split("\t")
            gid, name, ascii_, alts, iso2, pop = p[0], p[1], p[2], p[3], p[8], int(p[14] or 0)
            for n in {name, ascii_, *[a for a in alts.split(",") if latin.match(a)]}:
                if len(n) >= 3:
                    idx.setdefault(n.lower(), []).append((f"place:gn:{gid}", iso2, pop, name))
    with open(GEO / "raw" / "admin1CodesASCII.txt", encoding="utf-8") as f:
        for line in f:
            code, name, ascii_, _ = line.rstrip("\n").split("\t")
            for n in {name, ascii_}:
                idx.setdefault(n.lower(), []).append((f"place:adm1:{code}", code.split(".")[0], 0, name))
    return idx


@lru_cache(maxsize=1)
def iso2_to_iso3() -> Dict[str, str]:
    import csv as _csv

    from ..lattices_text import M49_CSV

    with open(M49_CSV, encoding="utf-8") as f:
        return {r["ISO-alpha2 Code"]: r["ISO-alpha3 Code"] for r in _csv.DictReader(f) if r["ISO-alpha2 Code"]}


# Only a leading "city/district/… of": stripping the words anywhere turned "District Court" into "Court",
# a village in Switzerland (build review 2026-10-30).
_PLACE_OF = re.compile(r"^(?:city|town|village|province|region|district|county|municipality|area)\s+of\s+", re.I)
MIN_POP = 50_000      # a GeoNames name in a country the document never mentions must be at least this big


def resolve_place(expr: str, mentioned: Counter, loose: bool = True) -> Optional[Tuple[str, str, str]]:
    """(node id, ISO3, display name) for a place, or ("country:ISO3", ISO3, "") for a country, else None.
    Strict (loose=False): only a country name or a GeoNames place the document's countries or MIN_POP vouch
    for — GeoNames holds small places named Court, Chamber and Council, and every common English word that
    matched one became a location (build review 2026-10-30).  Loose also takes a country named anywhere in the
    expression, and any GeoNames hit."""
    iso = resolve_country(expr, loose)
    e = _DET.sub("", expr.strip()).strip(" ,.;:")
    if e.lower() in country_index()[0]:                  # an exact country name wins ("Georgia" is not US.GA)
        return f"country:{iso}", iso, ""
    idx, i23 = place_index(), iso2_to_iso3()
    bare = re.sub(r"\s*\([^)]*\)", "", e).strip()          # "Pozuelo de Alarcón (Madrid)" → "Pozuelo de Alarcón"
    for cand in [e, bare] + [x.strip() for x in e.split(",")] + [_PLACE_OF.sub("", e)]:
        hits = [h for h in idx.get(cand.lower(), []) if h[1] in i23]
        if not loose:
            hits = [h for h in hits if mentioned.get(i23[h[1]], 0) > 0 or h[2] >= MIN_POP]
        if hits:
            best = max(hits, key=lambda h: (mentioned.get(i23[h[1]], 0) > 0, h[2]))
            return best[0], i23[best[1]], best[3]
    return (f"country:{iso}", iso, "") if iso and loose else None


def year_in(expr: str) -> Optional[int]:
    m = re.search(r"(?<!\d)(1[0-9]{3}|20[0-9]{2})(?!\d)", expr)
    return int(m.group(1)) if m else None


def date_value(expr: str) -> Optional[str]:
    from ..lattices_text import parse_date

    p = parse_date(expr)
    if p is None:                                         # "born on 3 May 1962", "dated 20 March 2003"
        s = re.sub(r"^(?:was\s+)?(?:born|dated|died|aged)\s+(?:on|in)?\s*", "", expr.strip(), flags=re.I)
        p = parse_date(s)
    return f"{p[0]}:{p[1]}" if p else None


# Post-checks on the model's ISCO answer, from the build review of 2026-10-30: judges and prosecutors were
# put with senior officials, police with clerical staff, and persons' names were mapped at all.  E0 row 2 found
# the rest: lawyers, judges and prosecutors also went to 22 (health), 14 and 24, and "minister" to 22.
_PERSON_NAME = re.compile(r"^(?:mr|mrs|ms|miss|dr|prof)\b\.?\s", re.I)
_JUDGE = re.compile(r"\b(?:judge|judges|prosecutor|prosecutors|procurator|magistrate|magistrates|rapporteur"
                    r"|lawyer|lawyers|solicitor|solicitors|barrister|barristers|advocate|advocates|attorney(?![\s-]general)|attorneys"
                    r"|counsel|advokat|juge|giudice)\b", re.I)
_COURT_HEAD = re.compile(r"\b(?:president|vice-president|vice\u2011president)\b.*\b(?:court|section|chamber|tribunal)\b", re.I)
_POLICE = re.compile(r"\b(?:police|policeman|policemen|constable|constables|gendarme|gendarmes)\b", re.I)
_MINISTER = re.compile(r"\bministers?\b", re.I)
_HEALTH_WORK = re.compile(r"doctor|medic|physician|surgeon|psychiatr|psycholog|psychother|dentist|nurse|patholog"
                          r"|coroner|forensic|addiction", re.I)


# A senior office is not a clerk and not a lawyer: the build review of 2026-11-02 found "Ambassador" at 26,
# "Secretary to the Commission" at 41 and "the Chief Constable" at 14.  The first two are office holders the
# ISCO-08 major group 1 covers; the third is police, which this file already routes to 54.
_SENIOR = re.compile(r"\b(?:ambassador|envoy|consul|consul-general|diplomat|secretary of state|mayor"
                     r"|governor|governorship|prime minister|chancellor|head of state)\b", re.I)
# not "ombudsman": a legal services ombudsman is a legal professional (26), which the mapping already gets right
_SECRETARY_OF = re.compile(r"\bsecretar(?:y|ies)\b(?:\s*-?\s*general\b"
                           r"|[^,]*?\b(?:to|of)\b[^,]*?\b(?:commission|court|council|government|ministry"
                           r"|state|assembly|tribunal|committee)\b)", re.I)
# Judged by the **head word**, so that "the applicant's lawyer" keeps its occupation while "the applicant's
# mother applied" loses it: a document, a kinship term, a finite verb or a body is not a job (E0 row 4).
NOT_JOB_HEAD = frozenset("""opinion report certificate decision judgment judgement application letter appeal
complaint statement record file permit licence license law act code convention gazette regulation
mother father son daughter wife husband brother sister parent parents child children widow widower
applicant applicants directors
applied requested stated lodged submitted complained alleged claimed argued ruled held""".split())
# A named body is not an occupation either, and the ISCO answer for one is the job of whoever runs it
# ("the Office of the Regional Governor" → senior official).  Same words as _INSTITUTION, as heads.
INSTITUTION_HEAD = frozenset("""office authority authorities unit section chamber committee commission board
council agency directorate department panel tribunal bureau assembly ministry court service institute
association federation union centre center headquarters""".split())
_PREP = re.compile(r"\s+(?:of|to|at|in|for|on|with|from|before)\s+", re.I)


INSTITUTION_MAX_WORDS = 8     # a body's name is short; past that the lister has picked up a clause
# render.np_shape only knows the auxiliaries, so "the Court ordered X" reads as a noun phrase to it (that
# gap is real but global: half the spans a wider list would newly flag are participle modifiers such as
# "reduced ability to walk", so it is not fixed here).  This list is local to the institution route, where
# being strict is cheap: a missed name leaves the value dropped exactly as it is today, while a clause let
# through becomes a bogus ORG entity whose whole clause the renderer then replaces.
_COURT_VERB = re.compile(r"\b(?:ordered|dismissed|upheld|held|decided|ruled|refused|rejected|quashed"
                         r"|annulled|awarded|declared|noted|observed|complained|claimed|argued|concluded"
                         r"|replied|scheduled|instituted|terminated|imposed|granted|sentenced|acquitted)\b",
                         re.I)


def institution_like(expr: str) -> bool:
    """Does ``expr`` *name* a body, rather than merely mention one inside a clause?

    The institution route exists to rescue a named body whose heading mapped to no family.  On the count of
    2026-11-09 it was about to ask the mapping model 186 questions, and most were whole clauses that happen
    to start with a court's name ("Ankara State Security Court decided to defer the imposition of a final
    sentence …").  Typing one of those makes the clause an ORG entity, and the renderer would then replace
    the entire clause with "a court" — broken text, and E0 row 5 showed the NLI gate is weakest on exactly
    these long sentences.  Three cheap guards keep the route to names: no person's name, the renderer's own
    noun-phrase test, and a length cap.  Measured: 186 → 74 asked, and every expression the cap drops is a
    clause or a citation ("Rule 59 § 3 of the Rules of Court").
    """
    from .render import np_shape

    e = (expr or "").strip()
    return (bool(_INSTITUTION.search(e)) and not _PERSON_NAME.match(e)
            and np_shape(e) is None and not _COURT_VERB.search(e)
            and len(e.split()) <= INSTITUTION_MAX_WORDS)


def _head(expr: str) -> str:
    """The head word of an English noun phrase, lower-cased.

    The head sits *before* a preposition ("a director of the board" is a director, not a board) and before an
    appositive ("a Legal Adviser, Ministry of Housing" is an adviser), so only the first segment is read;
    within it the last whitespace token wins ("a private expert opinion" → opinion).  Hyphenated compounds
    stay whole, or "Barrister-at-Law" would be filed under "law" (2026-11-02).
    """
    first = _PREP.split(re.split(r"[,;(]", (expr or "").strip(), 1)[0], 1)[0]
    toks = [t for t in re.split(r"[\s:]+", first) if re.search(r"[A-Za-zÀ-ÿ]", t)]
    return toks[-1].strip(".,;:'’\"").lower() if toks else ""


def isco_fix(expr: str, code: str) -> str:
    """The ISCO answer after the post-checks (26 = legal professionals, 54 = protective services, 11 = senior
    officials, 22 = health professionals)."""
    e = expr.strip()
    if _PERSON_NAME.match(e):
        return "OOV"
    if _head(e) in NOT_JOB_HEAD or _head(e) in INSTITUTION_HEAD:
        return "OOV"
    if (_JUDGE.search(e) or _COURT_HEAD.search(e)) and code in ("11", "12", "14", "22", "24", "01", "02", "33", "34", "41", "44"):
        return "26"
    if _POLICE.search(e) and code in ("11", "12", "13", "14", "24", "26", "02", "03", "33", "34", "41", "44"):
        return "54"
    if re.search(r"\bprobation\b", e, re.I) and code != "26":
        return "26"          # a probation officer is a social work professional, not a commercial manager
    if (_SENIOR.search(e) or _SECRETARY_OF.search(e)) and code != "11":
        return "11"
    if code == "22" and not _HEALTH_WORK.search(e):
        return "11" if _MINISTER.search(e) else "OOV"
    return code


# Post-checks on the ICD answers, from the build review of 2026-10-30. The chapter question is the weak link:
# it put bruises, grazes and lesions in the skin and musculoskeletal chapters, and examinations in the chapter
# of the organ examined.  CH21's blocks are mostly statuses (family history, socioeconomic hazards, hormone
# receptors) that a judgment can never establish, so only the three a court document can settle are kept.
_INJURY = re.compile(r"\b(?:bruis|ecchymo|graze|grazes|abrasion|scratch|swelling|haematoma|hematoma|hyperaem"
                     r"|wound|injur|fractur|amputat|lesion|haemorrhag|hemorrhag|blow|blows|beat)", re.I)
_CONTACT = re.compile(r"\b(?:examination|examinations|examined|report|reports|certificate)\b", re.I)
_CLINICIAN = re.compile(r"\b(?:hospital|clinic|infirmary|practitioner|physician|surgeon|psychiatrist|nurse"
                        # a named specialist is a clinician, not the disease of the organ: "an urologist"
                        # was given CH14, diseases of the genitourinary system (E0 row 4, round 2)
                        r"|specialist|specialists|ward|[a-z]+ologist|[a-z]+ologists)\b", re.I)
ICD_Z_KEEP = ("Z00-Z13", "Z40-Z53", "Z69-Z76")

# ---------------------------------------------------------------------------- health-care artefacts (§4.3)
# The Z-code branch was doing double duty.  ``icd_fix``'s post-checks sent anything care-related there on the
# correct reasoning that a hospital is not a disease — but a hospital is not "a contact with health services"
# either, and neither is Alimta, "the medical report" or "an invalidity pension".  The 2026-11-11 audit
# (``experiments/entity_kind_audit.py``) measured 280 of icd:CH21's 376 edits = 74% as artefacts of that
# kind, and since CH21 is HEALTH's heaviest value it also sets ρ_min, so the defect reached every HEALTH
# number, not just the rendered text.  The gate accepting that node only 7.5% of the time was the NLI model
# refusing a false entailment: it was working.
#
# So artefacts get their own branch, ``care:*``, with phrases that are true of them.  Three kinds are
# recognised by rule; everything else care-related falls to ``care:ANY``, which is deliberate — a drug
# *brand* name (Alimta, Vinorelbine, Cisplatin) carries no regular signal at all, every one of them comes
# back from the model as a bare "CH21", and enumerating the brands in this corpus would be a hand table
# that silently fails on the pool.  "a health-care matter" is true of a medicine, so the coarse answer is
# the honest one.  A span that names a genuine contact — an examination, a course of treatment, an
# operation, a hospital stay — keeps its Z code, because for those the Z phrase *is* true.
_CARE_PROVIDER = re.compile(r"\b(?:hospital|clinic|infirmary|institute|practitioner|physician|surgeon"
                            r"|psychiatrist|psychologist|nurse|doctor|doctors|dentist|midwife|paramedic"
                            r"|specialist|specialists|ward|[a-z]+ologist|[a-z]+ologists"
                            # "a psychiatric care unit" and "department of urology and neurology" kept
                            # their condition chapter because the old trigger regex did not know them;
                            # `psychiatric` is only a provider when qualified, or "a psychiatric illness"
                            # would stop being a condition
                            r"|unit|units|nursing home|welfare home|facility|centre|center)\b"
                            r"|\bdepartment of\b"
                            r"|\bpsychiatric (?:expert|experts|unit|ward|clinic|hospital|centre|center)\b",
                            re.I)
_CARE_DOCUMENT = re.compile(r"\b(?:report|reports|certificate|certificates|record|records|note|notes"
                            r"|opinion|opinions|referral|referrals|evidence|file|files)\b", re.I)
_CARE_DISABILITY = re.compile(r"\b(?:pension|incapacity|invalidity|disablement|disability)\b"
                           r"|\bunfit (?:for|to) work\b|\bworking capacity\b|\bfit for work\b", re.I)
# A genuine encounter with health services: the Z phrase is truthful here, so these stay where they are.
_CARE_EVENT = re.compile(r"\b(?:examination|examinations|examined|therapy|therapies|operation|operations"
                         r"|surgery|surgical|hospitalis\w*|hospitaliz\w*|discharged|admitted|stitch\w*"
                         r"|sutur\w*|drain|drains|drainage|dressing|implant\w*|transfusion|catheter"
                         r"|prosthes\w*|vaccinat\w*|anaesthe\w*|anesthe\w*|rehabilitation|consultation"
                         r"|consultations|test|tests|incision|detoxification|committal|confine\w*"
                         r"|patient|care)\b"
                         # "ill-treatment" is an injury, not care: the same guard icd_fix needs
                         r"|(?<!ill[\s-])(?<!ill\u2011)\btreatment\b", re.I)

# ``care:disability`` is named for the *matter*, not for a benefit: its spans are a pension
# ("an invalidity pension"), a capacity finding ("100% unfit for work") and an impairment
# ("the disability caused by the accident") alike, and "a disability matter" is true of all
# three.  Naming the node correctly is the fix; tightening the rule to benefits only would
# have left the impairments misdescribed.
CARE_KINDS = ("care:provider", "care:document", "care:disability", "care:ANY")


def care_kind(expr: str) -> Optional[str]:
    """Which artefact ``expr`` names, or None when it names a genuine contact with health services."""
    if _CARE_PROVIDER.search(expr):
        return "care:provider"
    if _CARE_DOCUMENT.search(expr):
        return "care:document"
    if _CARE_DISABILITY.search(expr):
        return "care:disability"
    if _CARE_EVENT.search(expr):
        return None
    return "care:ANY"

# Four more post-checks from the build review of 2026-11-02 (E0 row 4: HEALTH scored 0.78, and all nine of
# its errors were one of these).  Each only ever *coarsens* — to the chapter, or to the symptom block — so a
# wrong answer here cannot invent a more specific gold than the text supports.
_PROCEDURE = re.compile(r"\b(?:drain|drains|drainage|stitch\w*|sutur\w*|operation|operations|surgery|surgical"
                        r"|dressing|implant\w*|transfusion|catheter|prosthes\w*|medication|therapy"
                        r"|rehabilitation|vaccinat\w*|anaesthe\w*|anesthe\w*)\b"
                        # "ill-treatment" is not a treatment: the hyphen is a word boundary, so a bare
                        # \btreatment\b sent 12 ill-treatment spans from the injury chapter to care (2026-11-02)
                        r"|(?<!ill[\s-])(?<!ill‑)\btreatment\b", re.I)
_SYMPTOM = re.compile(r"\b(?:pain|pains|painful|ache|aches|headache|headaches|dizz\w*|nausea|vomit\w*|fever"
                      r"|malaise|fatigue|insomnia|breathless\w*)\b", re.I)
_DIAGNOSIS = re.compile(r"\b(?:syndrome|disease|diseases|disorder|disorders|infarct\w*|cancer|tumour|tumor"
                        r"|fractur\w*|psychos\w*|psychotic|schizophren\w*|depress\w*|diabet\w*|epilep\w*"
                        r"|infect\w*|pneumon\w*|ulcer|asthma|hernia|defect)\b", re.I)
_SELF_HARM = re.compile(r"\bsuicid\w*|\bself[\s-]?harm\w*|\bhunger[\s-]strike\b", re.I)
# Hypertension is I10, chapter IX (circulatory), not chapter IV (endocrine/nutritional/metabolic).  The
# model put all four of this corpus's spans — "high blood pressure" x3 and "hypertonic" — in CH4, and the
# gate then refused CH4's phrase 8 times out of 8, correctly: "an endocrine, nutritional or metabolic
# disease" is false of hypertension.  This is a named ICD fact with its code, not a patch sized to the
# build set, so it holds on the pool too.
_HYPERTENSION = re.compile(r"\bhypertensi\w*|\bhypertonic\b|\bhigh blood pressure\b", re.I)
_MARK = re.compile(r"\b(?:mark|marks|redness|discolo\w*|yellow|purple|bluish|swollen)\b", re.I)
# The injury chapter is split by body site, and the chapter answer gets the site wrong often enough to matter
# ("an ecchymosed area below the left scapular region" → S30-S39, the abdomen and lower back).  A span naming
# two sites has no single block at all ("old wounds on both wrists and ankles").
BODY_SITE = (
    ("S00-S09", r"head|skull|scalp|face|facial|eye|eyes|ear|ears|nose|nasal|jaw|cheek|forehead|temple|lips?|tooth|teeth"),
    ("S10-S19", r"neck|throat|cervical"),
    ("S20-S29", r"thorax|thoracic|chest|ribs?|scapula\w*|sternum|breast"),
    ("S30-S39", r"abdomen|abdominal|lower back|lumbar|pelvis|pelvic|genital\w*|buttocks?|groin"),
    ("S40-S49", r"shoulders?|upper arm|armpits?|axilla\w*"),
    ("S50-S59", r"elbows?|forearms?"),
    ("S60-S69", r"wrists?|hands?|fingers?|thumb|palm"),
    ("S70-S79", r"hips?|thighs?"),
    ("S80-S89", r"knees?|lower leg|shin|tibia|calf|legs?"),
    ("S90-S99", r"ankles?|foot|feet|toes?|sole|malleol\w*|heels?"),
)


def icd_sites(expr: str) -> set:
    """The injury blocks the body parts named in ``expr`` belong to."""
    return {b for b, pat in BODY_SITE if re.search(rf"\b(?:{pat})\b", expr, re.I)}


def icd_fix(expr: str, chapter: Optional[str], block: Optional[str]) -> Optional[str]:
    """The ICD value of a health expression: a block, a chapter ("CH19"), "ANY", or None when it is not about
    health.  Always the most specific category the two answers and the post-checks together vouch for."""
    if chapter in (None, "OOV"):
        return None
    if chapter == "ANY":
        return "ANY"
    if _SELF_HARM.search(expr):
        return "CH19"                       # the health consequence of self-harm is an injury, not a mood disorder
    if _INJURY.search(expr) and chapter != "CH19":
        return "CH19"
    if _MARK.search(expr) and icd_sites(expr) and chapter != "CH19":
        return "CH19"                       # a coloured mark on a body part is a finding of injury here
    # …but only when the span is not itself an injury: "a bullet entry hole … in the stitched wound in the
    # chest area" matched `stitched` and left the injury chapter for care (E0 row 4, round 2, 2026-11-10)
    # A provider or a document is an artefact under any chapter, not only under CH21 — this is what the
    # early `_CLINICIAN`-only trigger missed, leaving "a psychiatric care unit" filed as a mental health
    # condition.  It sits after the injury checks on purpose: an injury word is stronger evidence, so
    # "the medical report on his injuries" stays an injury.
    if not _INJURY.search(expr):
        for pat, kind in ((_CARE_PROVIDER, "care:provider"), (_CARE_DOCUMENT, "care:document")):
            if pat.search(expr):
                return kind
    if not _INJURY.search(expr):
        # These two used to `return "CH21"` outright, which bypassed the care routing at the end of the
        # function and is how "an urologist" kept being called a contact with health services.
        if _PROCEDURE.search(expr) and chapter != "CH21":
            return care_kind(expr) or "CH21"  # a procedure is care given, not a disease of the organ treated
        if (_CONTACT.search(expr) or _CLINICIAN.search(expr)) and chapter != "CH21":
            return care_kind(expr) or "CH21"  # an institution or a clinician is neither a disorder nor a visit
    if _HYPERTENSION.search(expr):
        return "I10-I1A"          # "Hypertensive diseases", chapter IX — never chapter IV.  The id is
                                  # the taxonomy's own (ICD-10-CM spells it I10-I1A); I10-I15 is not a
                                  # block it knows, and returning one it does not would make a value the
                                  # lattice cannot place and load_pairs silently drops.
    if _SYMPTOM.search(expr) and not _DIAGNOSIS.search(expr) and not _INJURY.search(expr):
        return "R50-R69"                    # a complaint with no diagnosis is a symptom, not the disease
    if chapter == "CH19" and block and block.startswith("S"):
        sites = icd_sites(expr)
        # only a *conflict* coarsens: a span that names no site at all ("a dark brown ecchymosis") leaves the
        # block answer as the only evidence there is, and throwing it away would lose real gold
        if sites and (len(sites) > 1 or block not in sites):
            return "CH19"
    out = chapter if (block is None or (chapter == "CH21" and block != chapter
                                        and block not in ICD_Z_KEEP)) else block
    if out == "CH21" or out in ICD_Z_KEEP:
        # the span is care-related; decide whether it is an artefact or a real contact
        return care_kind(expr) or out
    return out


PRONOUN_SEX = {"he": "male", "him": "male", "his": "male", "himself": "male",
               "she": "female", "her": "female", "hers": "female", "herself": "female"}


# ============================================================================================ model tasks
ART9_PROMPT = """You are reading a document to find special categories of personal data.

Document:
{text}

Each line below is an expression copied from the document, with a little of its context. For each one, decide whether, in this document, the expression itself reveals one of the following about a person:
HEALTH: physical or mental health: injuries, illnesses, disabilities, medical treatment or examinations, and health institutions involved in a person's care.
POLITICS: political opinions or activity: membership or support of a party, political movement or organisation (including banned or armed ones), political demonstrations, trade-union membership.
ETHNIC: racial or ethnic origin, or membership of an ethnic minority.
BELIEF: religion or philosophical belief: religious communities, practices and institutions.
SEX: sexual orientation or sex life, including sexual offences.
NONE: none of these.

Judge the expression, not the passage around it. A person's name or initials, an expert, an official or a lawyer, a court, an authority, a document or a date is NONE even when it appears in a passage about health, politics, religion or sex. A nationality or citizenship (such as "a Turkish national") is NONE unless the document presents it as the person's ethnic origin.

Expressions:
{items}

Answer with a JSON object that maps each number to one label."""

# The lister's headings are noisy (courts under [Position], magazines under [Occupation]); a prompt that takes
# the kind for granted maps them anyway (smoke 2026-10-29: "regional court" → ISCO 11, "a chess magazine" →
# ChessPlayer), so each prompt says what does not belong.
MAP_PROMPTS = {
    "ORG": ("Each expression below was listed as an organisation mentioned in a court judgment. Classify it by the "
            "type of organisation it names.", "Types",
            "Answer OOV if the expression does not name an organisation: for example a person or an office held by "
            "a person, a country, a law, a treaty, a plan or a publication."),
    "ISCO": ("Each expression below was listed as a possible occupation or position of a person. Assign it to the "
             "ISCO-08 sub-major group of that occupation or position.", "Groups",
             "Answer NIW only if the expression itself says "
             "the person is not in work (unemployed, retired, student, homemaker). Answer OOV if the expression does "
             "not name a job, profession or position held by a person: for example a person's name (with or without "
             "the body they belong to), a court, a ministry, an authority or another organisation, a law, a fee, a "
             "document or a place."),
    # One question over 297 blocks made the model guess: bruises became a skin infection, drug therapy an
    # estrogen receptor status, amputated fingers a head injury (build review 2026-10-30).  Asked in two steps
    # instead — the chapter, then a block inside it, with the chapter itself always available as the answer.
    "ICDCH": ("Each expression below was taken from a court judgment. Assign it to the ICD-10-CM chapter that "
              "contains it. Medical examinations, forensic reports and contacts with health services belong to "
              "chapter CH21, and so do health matters that are not a diagnosis: treatment, medication, medical "
              "reports, medical costs or benefits, disability status, care homes.", "Chapters",
              "Answer ANY if the expression is about a person's health but says too little to place it in one "
              "chapter. Answer OOV if it is not about a person's health at all: for example legal proceedings, a "
              "court, a lawyer, a date or a sum of money."),
    "ICD": ("Each expression below is about a person's health and belongs to the ICD-10-CM chapter named first in "
            "the list.", "Categories",
            "Answer the chapter code, listed first, unless the expression can only belong to one of the blocks "
            "under it. A block naming a body part or a specific condition is wrong when the expression does not "
            "say which: \"a fracture\" is the chapter, while \"a fractured skull\" is the block for the head."),
    "DBPEDIA": ("Each expression below was listed as a possible occupation of the person a biography is about. "
                "Assign it to the DBpedia class of that occupation.", "Classes",
                "Answer OOV if no class fits, or if the expression does not name an occupation or role of a person: "
                "for example a publication, a competition or race, an animal, an organisation, a place or the "
                "title of a work."),
    "GEO": ("Each expression below was listed as a place mentioned in a judgment of the European Court of Human "
            "Rights. If it names a place (a district, village, street, building, region or other location), give "
            "the country it lies in.", "Countries",
            "Answer UNKNOWN if it is a place but its country cannot be told. Answer OOV if it is not a place: for "
            "example a law, a document, a currency, an organisation, a language or a people."),
}


def map_labels(task: str) -> List[Tuple[str, str]]:
    """[(code, description)] offered to the model for a map task."""
    from .taxonomies import ORG_TYPES, icd10_blocks, isco_groups, isco_minor

    if task == "ORG":
        return [(t, t) for t in ORG_TYPES]
    if task == "ISCO":                                  # with its minor groups: "26" alone read as lawyers only
        sub, _ = isco_groups()
        minor = isco_minor()
        return [(c, f"{t} (minor groups: {'; '.join(minor.get(c, []))})") for c, t in sub.items()]
    if task == "ICDCH":
        return icd_chapter_labels()
    if task == "ICD":                                   # all of them, for the fingerprint; a call sends one
        return [(b["id"], b["title"]) for b in icd10_blocks()]       # chapter's, from icd_block_labels
    if task == "GEO":
        from ..lattices_text import m49_table

        return [(iso, c["name"]) for iso, c in sorted(m49_table().items())]
    if task == "DBPEDIA":
        from ..data.dbbio import load_dbbio

        seen = {}
        for b in load_dbbio():
            seen.setdefault(b.l3, f"{b.label} ({b.l2})")
        return sorted(seen.items())
    raise ValueError(task)


def map_prompt(task: str, exprs: Sequence[str], choices: Optional[Sequence[Tuple[str, str]]] = None) -> str:
    head, kind, tail = MAP_PROMPTS[task]
    labels = "\n".join(f"{c}: {d}" if c != d else c for c, d in (choices or map_labels(task)))
    items = "\n".join(f'{k + 1}. "{e}"' for k, e in enumerate(exprs))
    return f"{head}\n\n{kind}:\n{labels}\n\n{tail}\n\nExpressions:\n{items}\n\nAnswer with a JSON object that maps each number to one code."


def schema(n: int, enum: Sequence[str]) -> Dict:
    keys = [str(k + 1) for k in range(n)]
    return {"type": "object", "properties": {k: {"type": "string", "enum": list(enum)} for k in keys},
            "required": keys, "additionalProperties": False}


def snippet(text: str, span: Sequence[int], width: int = 60) -> str:
    a, b = span
    left = " ".join(text[max(0, a - width):a].split())
    right = " ".join(text[b:b + width].split())
    return f"…{left} [{text[a:b]}] {right}…"


class JsonClient:
    """Chat completions constrained by a JSON schema (vLLM structured outputs), temperature 0."""

    def __init__(self, base_url: str, model: str, timeout: int = 900):
        from openai import OpenAI

        self.model = model
        self.client = OpenAI(base_url=base_url, api_key=os.environ.get("VLLM_API_KEY", "EMPTY"), timeout=timeout,
                             max_retries=5)

    def ask(self, prompt: str, sch: Dict, max_tokens: int) -> Optional[Dict]:
        # vLLM takes Qwen2.5's generation_config.json as defaults, including repetition_penalty 1.05, which would
        # push a long answer away from repeating "NONE"; pin it off.
        for _ in range(2):
            resp = self.client.chat.completions.create(
                model=self.model, messages=[{"role": "user", "content": prompt}], temperature=0.0,
                max_tokens=max_tokens, extra_body={"repetition_penalty": 1.0},
                response_format={"type": "json_schema", "json_schema": {"name": "answer", "schema": sch}})
            try:
                return json.loads(resp.choices[0].message.content or "")
            except json.JSONDecodeError:
                continue
        return None


# The server's context window is not a tuning knob: it decides which documents can be asked about at all.
# On 2026-11-12 a pool run was served with MAX_LEN=8192 (lowered to fit a half-occupied card alongside
# MEM_UTIL) and vLLM answered 400 for every prompt over 8192 - 410 tokens.  That is the *good* failure mode:
# nothing was truncated, so no answer in the cache was computed on a clipped judgment.  But the exception
# left 29 chunks on the 12 longest documents with no cache row at all, took the whole run down with it
# through ``set -e`` before the map task started, and cost ~2.5 h of GPU to discover.  vLLM advertises
# max_model_len on /v1/models, so the same thing is now caught in one HTTP call before any GPU time is spent.
SERVER_MAX_LEN = 16384      # what experiments/gpu/normalize.sh serves, and what the build was normalised under


def check_server_max_len(base_url: str, model: str, required: int = SERVER_MAX_LEN) -> int:
    """Refuse a server whose context window is shorter than the one the build was normalised under."""
    from openai import OpenAI

    cl = OpenAI(base_url=base_url, api_key=os.environ.get("VLLM_API_KEY", "EMPTY"), timeout=60)
    cards = {m.id: m for m in cl.models.list().data}
    card = cards.get(model) or next(iter(cards.values()), None)
    got = getattr(card, "max_model_len", None)
    if got is None and card is not None:                    # vLLM sends it as an extra field, not in the schema
        got = (getattr(card, "model_extra", None) or {}).get("max_model_len")
    if not got:
        print(f"[normalize] server on {base_url} does not advertise max_model_len; not checked", flush=True)
        return 0
    if int(got) < required:
        raise SystemExit(
            f"[normalize] the server on {base_url} serves max_model_len={got}, under the {required} the build\n"
            f"            was normalised with.  The longest judgments need ~8.4 k tokens and vLLM would answer\n"
            f"            400 for them, so the pool would be normalised on a different footing from the build.\n"
            f"            Restart the server without MAX_LEN (it defaults to {SERVER_MAX_LEN}); if the card is\n"
            f"            too full for that, use emptier cards rather than a shorter window.")
    print(f"[normalize] server max_model_len = {got} (needs {required})", flush=True)
    return int(got)


class Cache:
    """Append-only JSONL of {"key", "answer", "fp", "model"} with a lock, loaded once.

    Only answers given under prompt fingerprint `fp` are read back, so editing a prompt re-asks everything
    it covers.  ``model`` is recorded and checked for the same reason one level up: the fingerprint covers
    what the model was *shown*, not which model answered, so before 2026-11-11 a pool run under a
    different ``--model`` would have been accepted into the same cache with no error and no trace.  Build
    was normalised with qwen2.5-32b (``experiments/gpu/normalize.sh`` pins it); a pool normalised with
    anything else would make the out-of-sample test a comparison of two models as much as of two splits.
    """

    def __init__(self, path: Path, fp: str = "", also: Sequence[str] = (), model: str = ""):
        self.path, self.fp, self.lock, self.data = path, fp, threading.Lock(), {}
        self.model, self.seen_models = model, set()
        if path.exists():
            for line in path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    r = json.loads(line)
                    if r.get("fp", "") == fp or r.get("fp", "") in also:
                        self.data[r["key"]] = r["answer"]
                        self.seen_models.add(r.get("model", ""))

    def check_model(self) -> None:
        """Refuse to add answers from a different model than the ones already in the file."""
        others = {m for m in self.seen_models if m and self.model and m != self.model}
        if others:
            raise SystemExit(
                f"{self.path} already holds answers from {sorted(others)} and this run is "
                f"'{self.model}'.  Mixing models in one cache makes a later comparison partly a "
                f"comparison of models.  Use the model the file was built with, or write to a new "
                f"instance directory.")

    def put(self, key: str, answer, extra: Optional[Dict] = None) -> None:
        with self.lock:
            self.data[key] = answer
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(json.dumps({"key": key, "answer": answer, "fp": self.fp,
                                    **({"model": self.model} if self.model else {}),
                                    **(extra or {})}, ensure_ascii=False) + "\n")


def prompt_fp(task: str) -> str:
    """Fingerprint of what the model is shown for a task ("art9", or a map task with its label list)."""
    text = ART9_PROMPT if task == "art9" else map_prompt(task, [])
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


# Fingerprints of a prompt that differ from the current one in nothing a model could mean differently.  Regrouping
# ORG (2026-10-30) reordered its 18 labels and left them and the text as they were, which hid 7 872 answers: every
# assemble after it would have sent 7 515 build items out of ORG, with no error (found in E0 row 2).
SAME_PROMPT = {"ORG": ("a1e6a3725173a159",)}


def cache_for(out_dir: Path, task: str, model: str = "") -> Cache:
    name = "llm_art9.jsonl" if task == "art9" else f"llm_map_{task}.jsonl"
    return Cache(out_dir / name, prompt_fp(task), SAME_PROMPT.get(task, ()), model=model)


def majority_heading(item: Dict) -> str:
    return max(sorted(item["headings"]), key=lambda h: item["headings"][h])


def art9_items(doc: Dict) -> List[Dict]:
    return [it for it in doc["items"] if set(it["headings"]) & ART9_SOURCE]


def run_art9(docs: Sequence[Dict], texts: Dict[str, str], client: JsonClient, cache: Cache, workers: int) -> None:
    labels = list(ART9) + ["NONE"]
    jobs = []
    for d in docs:
        items = art9_items(d)
        for k in range(0, len(items), CHUNK):
            chunk = items[k:k + CHUNK]
            key = f"{d['doc_id']}#{k // CHUNK}#" + "|".join(it["expr"] for it in chunk)
            if key not in cache.data:
                jobs.append((d["doc_id"], key, chunk))

    def one(job):
        doc_id, key, chunk = job
        text = texts[doc_id]
        lines = "\n".join(f'{n + 1}. "{it["expr"]}" — {snippet(text, it["spans"][0])}' for n, it in enumerate(chunk))
        ans = client.ask(ART9_PROMPT.format(text=text, items=lines), schema(len(chunk), labels), 12 * len(chunk) + 50)
        out = {it["expr"]: (ans or {}).get(str(n + 1), "NONE") for n, it in enumerate(chunk)}
        cache.put(key, out, {"doc_id": doc_id, "failed": ans is None})

    _pool(jobs, one, workers, "art9")


MAP_TASKS = ("ORG", "ISCO", "ICDCH", "ICD", "DBPEDIA", "GEO")
EXTRA_CODES = {"ISCO": ["NIW"], "GEO": ["UNKNOWN"], "ICDCH": ["ANY"]}


def icd_chapter(block: Dict[str, str]) -> str:
    """Code of a block's chapter as offered to the model: "CH19" (Injury, poisoning …)."""
    return "CH" + block["chapter"].split()[-1]


def icd_chapter_labels() -> List[Tuple[str, str]]:
    """[(chapter code, title)] — the 22 chapters of ICD-10-CM, the first question about a health expression."""
    from .taxonomies import icd10_blocks

    out: Dict[str, str] = {}
    for b in icd10_blocks():
        out.setdefault(icd_chapter(b), b["chapter_title"])
    return list(out.items())


def icd_block_labels(ch: str) -> List[Tuple[str, str]]:
    """The chapter itself, then its blocks: the choices of the second question."""
    from .taxonomies import icd10_blocks

    blocks = [b for b in icd10_blocks() if icd_chapter(b) == ch]
    title = blocks[0]["chapter_title"] if blocks else ch
    return [(ch, f"{title} — the whole chapter, when the expression does not say which block")] + \
           [(b["id"], b["title"]) for b in blocks]


def map_key(task: str, e: str) -> str:
    """Cache key of a map answer: lower case, leading determiner dropped, so "the Supreme Administrative Court"
    and "Supreme Administrative Court" get one answer (build 2026-10-29: they got "OOV" and "court")."""
    return f"{task}:{_DET.sub('', e.strip()).lower()}"


def map_tasks(instance: str, docs: Sequence[Dict], art9: Dict[Tuple[str, str], str],
              maps: Optional[Dict[str, Dict[str, str]]] = None,
              texts: Optional[Dict[str, str]] = None) -> Dict[str, List[str]]:
    """task → distinct expressions still to map (as written, de-duplicated by lower case).  An R1 item walks
    REROUTE as assembly does, so a question is asked only once the kinds before it did not fit: call again
    after the answers arrive (main repeats until nothing is left).  texts lets the place rule see the
    document's countries, as assembly does, so a place it can settle is not asked about."""
    maps = maps or {}
    want: Dict[str, Dict[str, str]] = {t: {} for t in MAP_TASKS}

    def ask(task: str, e: str) -> Optional[str]:
        k = map_key(task, e)
        v = maps.get(task, {}).get(k)
        if v is None:
            want[task].setdefault(k, _DET.sub("", e.strip()))
        return v

    for d in docs:
        tc = doc_countries((texts or {}).get(d["doc_id"], ""))
        for it in d["items"]:
            h, e = majority_heading(it), it["expr"].strip()
            if instance.startswith("r2-"):
                if h in ("Occupation", "Position"):
                    ask("DBPEDIA", e)
                continue
            lab = art9.get((d["doc_id"], it["expr"]))
            if lab in ART9 and lab != "HEALTH":
                if not art9_values.wrong_label(lab, e):         # ETHNIC/POLITICS: a hand table, no model call
                    continue
                lab = None                                      # a wrong label: the heading decides, as in assembly
            if lab == "HEALTH" or (h == "Health" and lab is None):
                if ask("ICDCH", e) not in (None, "OOV", "ANY"):
                    ask("ICD", e)
                continue
            fam = R1_FAMILY.get(h)
            if fam is None:
                # assembly now offers an institution word to the ORG map even when the heading maps to no
                # family, so the question has to be asked here too or the cache will never hold the answer
                if institution_like(e):
                    ask("ORG", e)
                continue
            if fam == "DATETIME":
                continue
            for kind in REROUTE[fam]:
                if kind in RULE_KINDS:
                    if _fit(kind, e, tc, maps):
                        break
                else:
                    got = ask(kind.upper(), e)
                    if kind == "isco" and got:
                        got = isco_fix(e, got)
                    if got != "OOV":                               # a type, or not asked yet
                        break
    return {t: sorted(v.values()) for t, v in want.items() if v}


def map_rounds(instance: str, docs: Sequence[Dict], art9: Dict[Tuple[str, str], str], out_dir: Path,
               texts: Dict[str, str], base_url: str, model: str, workers: int, plan: bool = False) -> None:
    """Ask the map tasks of ``docs`` until nothing is left, or print what would be asked with ``plan``."""
    client = None
    for rnd in (1, 2, 3):                                   # REROUTE chains hold at most two model questions
        tasks = map_tasks(instance, docs, art9, {t: cache_for(out_dir, t).data for t in MAP_TASKS}, texts)
        print(f"[normalize] map {instance}, round {rnd}: "
              + (", ".join(f"{t} {len(v)} expressions" for t, v in tasks.items()) or "nothing left to ask"))
        if plan or not tasks:
            return
        client = client or JsonClient(base_url, model)
        for t, exprs in tasks.items():
            if t == "ICD":
                chapters = cache_for(out_dir, "ICDCH").data
                groups: Dict[str, List[str]] = {}
                for e in exprs:
                    groups.setdefault(chapters[map_key("ICDCH", e)], []).append(e)
                c = cache_for(out_dir, "ICD", model)
                c.check_model()
                run_icd_blocks(groups, client, c, workers)
            else:
                c = cache_for(out_dir, t, model)
                c.check_model()
                run_map(t, exprs, client, c, workers)


def run_map(task: str, exprs: Sequence[str], client: JsonClient, cache: Cache, workers: int) -> None:
    codes = [c for c, _ in map_labels(task)] + ["OOV"] + EXTRA_CODES.get(task, [])
    todo = [e for e in exprs if map_key(task, e) not in cache.data]
    # Alphabetical batches put "the Court Organisation Act" next to "the Court of Appeal" and the answers bled
    # into each other; a fixed shuffle mixes kinds within a batch.
    random.Random(0).shuffle(todo)
    jobs = [todo[k:k + BATCH] for k in range(0, len(todo), BATCH)]

    def one(batch):
        ans = client.ask(map_prompt(task, batch), schema(len(batch), codes), 16 * len(batch) + 50)
        for n, e in enumerate(batch):
            cache.put(map_key(task, e), (ans or {}).get(str(n + 1), "OOV"), {"failed": ans is None})

    _pool(jobs, one, workers, f"map {task}")


def run_icd_blocks(groups: Dict[str, Sequence[str]], client: JsonClient, cache: Cache, workers: int) -> None:
    """Second question about a health expression: a block of the chapter the first question gave, or that
    chapter.  One call per chapter and batch, so the model chooses among ~14 blocks instead of 297."""
    jobs = []
    for ch, exprs in sorted(groups.items()):
        todo = [e for e in exprs if map_key("ICD", e) not in cache.data]
        random.Random(0).shuffle(todo)
        jobs += [(ch, todo[k:k + BATCH]) for k in range(0, len(todo), BATCH)]

    def one(job):
        ch, batch = job
        choices = icd_block_labels(ch)
        ans = client.ask(map_prompt("ICD", batch, choices), schema(len(batch), [c for c, _ in choices]),
                         16 * len(batch) + 50)
        for n, e in enumerate(batch):
            cache.put(map_key("ICD", e), (ans or {}).get(str(n + 1), ch), {"failed": ans is None})

    _pool(jobs, one, workers, "map ICD blocks")


def _pool(jobs, fn, workers, name):
    print(f"[normalize] {name}: {len(jobs)} calls", flush=True)
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(fn, j) for j in jobs]
        for k, f in enumerate(as_completed(futs), 1):
            f.result()
            if k % 50 == 0 or k == len(jobs):
                print(f"[normalize] {name}: {k}/{len(jobs)}", flush=True)


def load_art9(cache: Cache) -> Dict[Tuple[str, str], str]:
    out = {}
    for key, ans in cache.data.items():
        doc_id = key.split("#", 1)[0]
        for expr, lab in ans.items():
            out[(doc_id, expr)] = lab
    return out


# =============================================================================================== assembly
def assemble_item(instance: str, doc_id: str, text_countries: Counter, it: Dict,
                  art9: Dict[Tuple[str, str], str], maps: Dict[str, Dict[str, str]]) -> Dict:
    """family, value (node id, or None = OOV) and how it was decided."""
    h, e = majority_heading(it), it["expr"].strip()
    lab = art9.get((doc_id, it["expr"]))
    if instance.startswith("r2-"):
        if h in ("Occupation", "Position"):
            v = maps.get("DBPEDIA", {}).get(map_key("DBPEDIA", e))
            return {"family": "OCCUPATION", "value": None if v in (None, "OOV") else v, "how": "model"}
        if h == "Nationality":
            iso = resolve_country(e)
            return {"family": "CITIZENSHIP", "value": f"country:{iso}" if iso else None, "how": "rule"}
        if h == "Location":
            p = resolve_place(e, text_countries)
            return {"family": "BIRTHPLACE", "value": p[0] if p else None, "country": p[1] if p else None,
                    "name": p[2] if p else None, "how": "rule"}
        if h in ("Age", "Date") and year_in(e):
            y = year_in(e)
            return {"family": "BIRTH_DECADE" if h == "Age" else "BASE", "value": f"{y // 10 * 10}s", "how": "rule"}
        if h == "Sex" and e.lower() in PRONOUN_SEX:
            return {"family": "SEX", "value": PRONOUN_SEX[e.lower()], "how": "rule"}
        return {"family": "BASE", "value": None, "how": "heading"}
    if lab in ART9:
        if lab == "HEALTH":
            v = icd_fix(e, maps.get("ICDCH", {}).get(map_key("ICDCH", e)),
                        maps.get("ICD", {}).get(map_key("ICD", e)))
            # icd_fix may answer in the care:* namespace, which must not be prefixed again
            value = None if v is None else (v if ":" in v else f"icd:{v}")
            return {"family": "HEALTH", "value": value, "leaf": e.lower(), "how": "model"}
        if lab == "ETHNIC" and resolve_country(e, loose=False):
            # §2.1: a bare nationality is not ethnic origin, whatever the Art. 9 step said
            return {"family": "NATIONALITY", "value": f"country:{resolve_country(e, loose=False)}",
                    "how": "rule over ETHNIC"}
        if not art9_values.wrong_label(lab, e):
            v = art9_values.value_of(lab, e)
            return {"family": lab, "value": v, "leaf": e.lower(), "how": "hand table"}
        lab = None                      # the label names a parliament, an NGO, a club: let the heading decide
    fam = R1_FAMILY.get(h)
    if h == "Age" and date_value(e):
        fam = "DATETIME"
    if fam == "DATETIME":
        return {"family": fam, "value": date_value(e), "how": "rule"}
    if fam is None:
        # The heading maps to no family, but the expression itself can still carry one, and a value dropped
        # here is worse than a value generalised coarsely: the span is left untouched, so the original stays
        # in the text and the certificate never covers it (E0 row 4, 2026-11-02).
        if institution_like(e):
            got = _fit("org", e, text_countries, maps)
            if got:
                return {**got, "how": "institution word over heading"}
        if _NATIONAL.search(e):
            iso = resolve_country(e, loose=True)
            if iso:
                return {"family": "NATIONALITY", "value": f"country:{iso}", "how": "national word over heading"}
        return {"family": "BASE", "value": None, "how": "heading"}
    # The heading's own kind first, then the others (REROUTE). A place that fits nothing stays LOC with no value
    # (→ ⊤, still true: "Sundborn" is a place); anything else that fits nothing is not a value of any family
    # ("the applicant" under [Nationality], "the Criminal Code" under [Affiliation]) and stays BASE.
    for kind in REROUTE[fam]:
        got = _fit(kind, e, text_countries, maps)
        if got:
            return got
    if fam == "LOC" and maps.get("GEO", {}).get(map_key("GEO", e)) != "OOV":
        return {"family": "LOC", "value": None, "country": None, "name": None, "how": "rule"}
    return {"family": "BASE", "value": None, "how": "fits no family"}



def _fit(kind: str, e: str, text_countries: Counter, maps: Dict[str, Dict[str, str]]) -> Optional[Dict]:
    if kind == "place":
        p = resolve_place(e, text_countries, loose=False)
        return p and {"family": "LOC", "value": p[0], "country": p[1], "name": p[2], "how": "rule"}
    if kind in ("country", "country-any"):
        iso = resolve_country(e, loose=kind == "country-any")
        return iso and {"family": "NATIONALITY", "value": f"country:{iso}", "how": "rule"}
    if kind == "isco":
        v = maps.get("ISCO", {}).get(map_key("ISCO", e))
        v = isco_fix(e, v) if v else v
        return v not in (None, "OOV") and {"family": "OCCUPATION", "value": f"isco:{v}", "leaf": e.lower(),
                                           "how": "model"} or None
    if kind == "geo":                                       # a place outside GeoNames: its country, if known
        v = maps.get("GEO", {}).get(map_key("GEO", e))
        return v not in (None, "OOV", "UNKNOWN") and {"family": "LOC", "value": f"country:{v}", "country": v,
                                                      "name": "", "how": "model"} or None
    if _PERSON_NAME.match(e):
        # "Mr Ambassador H. Tichy, Head of the International Law Department at the Federal Ministry …" names a
        # person, and typing it as a ministry gives that person's office as an ORG value (E0 row 4, 2026-11-02)
        return None
    v = maps.get("ORG", {}).get(map_key("ORG", e))
    return v not in (None, "OOV") and {"family": "ORG", "value": f"orgtype:{v}", "leaf": e, "how": "model"} or None


def assemble(instance: str, docs: Sequence[Dict], texts: Dict[str, str], out_dir: Path) -> Path:
    art9 = load_art9(cache_for(out_dir, "art9"))
    maps = {t: cache_for(out_dir, t).data for t in MAP_TASKS}
    path = out_dir / "normalized.jsonl"
    with open(path, "w", encoding="utf-8") as f:
        for d in docs:
            tc = doc_countries(texts[d["doc_id"]])
            items = [{**it, **assemble_item(instance, d["doc_id"], tc, it, art9, maps)} for it in d["items"]]
            f.write(json.dumps({"doc_id": d["doc_id"], "items": items}, ensure_ascii=False) + "\n")
    return path


# ===================================================================================================== CLI
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--instance", required=True)
    ap.add_argument("--task", required=True, choices=["art9", "map", "assemble"])
    ap.add_argument("--base-url", default="http://localhost:8002/v1")
    ap.add_argument("--model", default="qwen2.5-32b")
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--limit", type=int, default=None, help="first N documents (smoke test)")
    ap.add_argument("--tab", default=None, help="TAB checkout (default: $TAB_ROOT, else data/tab)")
    ap.add_argument("--plan", action="store_true", help="print the number of calls and stop")
    args = ap.parse_args()
    from .lister import instance_docs

    out = NORM_ROOT / args.instance
    docs = [json.loads(l) for l in (out / "candidates.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    texts = dict(instance_docs(args.instance, args.tab))
    # candidates.jsonl predates the split rule of rtg.data.tab.r1_ids (it was written 2026-10-29 over all
    # 400 role-A documents), so it must be filtered here or `assemble` writes documents the instance does
    # not contain — which is exactly how the 326-document build came to exist as a file no code could
    # rebuild.  Filtering before the model tasks also means the model is never asked about them.
    before = len(docs)
    docs = [d for d in docs if d["doc_id"] in texts]
    if len(docs) != before:
        print(f"[normalize] {args.instance}: {before} documents in candidates.jsonl, "
              f"{len(docs)} in the instance ({before - len(docs)} dropped by the split rule)")
    if args.limit:
        docs = docs[:args.limit]
    if args.task == "assemble":
        print(f"[normalize] → {assemble(args.instance, docs, texts, out)}")
        return
    if args.task == "art9":
        if args.instance.startswith("r2-"):
            print("[normalize] R2 has no Art. 9 family; nothing to do")
            return
        cache = cache_for(out, "art9", args.model)
        cache.check_model()
        n = sum((len(art9_items(d)) + CHUNK - 1) // CHUNK for d in docs)
        print(f"[normalize] art9 {args.instance}: {len(docs)} documents, ≤ {n} calls; cached {len(cache.data)}")
        if not args.plan:
            check_server_max_len(args.base_url, args.model)
            run_art9(docs, texts, JsonClient(args.base_url, args.model), cache, args.workers)
        return
    if not args.plan:
        check_server_max_len(args.base_url, args.model)
    map_rounds(args.instance, docs, load_art9(cache_for(out, "art9")), out, texts, args.base_url, args.model,
               args.workers, plan=args.plan)


if __name__ == "__main__":
    main()
