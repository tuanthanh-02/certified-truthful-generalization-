"""R1 lattices built from the normalizer's output (docs/experiments.md §4.3).

Input: runs/rtg/norm/r1-build/normalized.jsonl (rtg.text.normalize --task assemble).  Values come from build
only; a pool value outside the lattice is OOV → ⊤.  The model-free lattices (dates, R2) are in
rtg.lattices_text, which this module reuses for geography, cost-by-level and saving.

    HEALTH       ICD-10-CM block → chapter → "a health matter"; the value "ANY" is ⊤ itself (the normalizer
                 could place it no further).  Predicate s: mental health (chapter 5).
    ORG          organisation type → group → "an organisation".
    OCCUPATION   ISCO-08 sub-major → major → "an occupation", plus the branch "not in work" (predicate s).
    LOC          place → country → M49 sub-region → region → "a place".
    NATIONALITY  country → sub-region → region → "a country".

Render phrases are singular noun phrases: §4.4 fits them to the span's grammar and an NLI gate checks the
result.  Two nodes must never render to the same string, so there is no silent fall-back to the ⊤ phrase; a
title no rule handles keeps its own words and is listed in r1_render_review.csv for a human pass.

ETHNIC and POLITICS are hand-built (§4.3); --draft writes the build expressions, grouped as a first pass, to
experiments/lattices/draft_{ethnic,politics}.csv for review.

    python -m rtg.lattices_r1            # write experiments/lattices/r1_*.json
    python -m rtg.lattices_r1 --draft    # ETHNIC/POLITICS drafts to review
"""

from __future__ import annotations

import argparse
import collections
import csv
import json
import re
from pathlib import Path
from typing import Dict, List, Tuple

from .lattices_text import (GEO_LEVEL, OUT, geo_chain, geo_render, m49_table, save, smoothed_prior,
                            typed_lattice)

ROOT = Path(__file__).resolve().parents[1]
NORM = ROOT / "runs" / "rtg" / "norm"
PRIOR_ALPHA = 0.01
GEO = ROOT / "data" / "geo"

# ------------------------------------------------------------------------------------------- render phrases
ORG_PHRASE = {
    "court": "a court", "prosecution service": "a prosecution service",
    "police or gendarmerie": "a police or gendarmerie force",
    "prison or detention facility": "a prison or detention facility", "armed forces": "an armed force",
    "ministry or central government": "a ministry or central government body", "parliament": "a parliament",
    "local or regional government": "a local or regional authority", "other public body": "a public body",
    "political party or movement": "a political party or movement", "trade union": "a trade union",
    "religious organisation": "a religious organisation", "international organisation": "an international organisation",
    "non-governmental organisation": "a non-governmental organisation", "media outlet": "a media outlet",
    "company": "a company", "school or university": "a school or university",
    "hospital or health institution": "a hospital or health institution",
}
ISCO_PHRASE = {
    "0": "a member of the armed forces", "1": "a manager", "2": "a professional",
    "3": "a technician or associate professional", "4": "a clerical support worker",
    "5": "a service or sales worker", "6": "a skilled agricultural, forestry or fishery worker",
    "7": "a craft or related trades worker", "8": "a plant or machine operator", "9": "an elementary worker",
    "01": "a commissioned armed forces officer", "02": "a non-commissioned armed forces officer",
    "03": "a member of the armed forces of other rank",
    "11": "a chief executive, senior official or legislator", "12": "an administrative or commercial manager",
    "13": "a production or specialised services manager", "14": "a hospitality, retail or other services manager",
    "21": "a science or engineering professional", "22": "a health professional", "23": "a teaching professional",
    "24": "a business or administration professional",
    "25": "an information and communications technology professional",
    "26": "a legal, social or cultural professional", "31": "a science or engineering associate professional",
    "32": "a health associate professional", "33": "a business or administration associate professional",
    "34": "a legal, social or cultural associate professional",
    "35": "an information and communications technician", "41": "a general or keyboard clerk",
    "42": "a customer services clerk", "43": "a numerical or material recording clerk",
    "44": "a clerical support worker of another kind", "51": "a personal service worker", "52": "a sales worker",
    "53": "a personal care worker", "54": "a protective services worker",
    "61": "a market-oriented skilled agricultural worker",
    "62": "a market-oriented skilled forestry, fishery or hunting worker",
    "63": "a subsistence farmer, fisher, hunter or gatherer", "71": "a building or related trades worker",
    "72": "a metal, machinery or related trades worker", "73": "a handicraft or printing worker",
    "74": "an electrical or electronics trades worker",
    "75": "a food processing, woodworking, garment or other craft worker",
    "81": "a stationary plant or machine operator", "82": "an assembler",
    "83": "a driver or mobile plant operator", "91": "a cleaner or helper",
    "92": "an agricultural, forestry or fishery labourer",
    "93": "a labourer in mining, construction, manufacturing or transport", "94": "a food preparation assistant",
    "95": "a street sales or service worker", "96": "a refuse worker or other elementary worker",
}
ICD_CHAPTER_PHRASE = {
    "CH1": "an infectious or parasitic disease", "CH2": "a tumour",
    "CH3": "a disease of the blood or immune system", "CH4": "an endocrine, nutritional or metabolic disease",
    # "a mental, behavioural or neurodevelopmental disorder" is the ICD chapter title and the gate
    # almost never accepts it: recall 0.048, margin -0.006 against 0.819 / +0.679 for this one
    # (phrase_bakeoff.HEALTH, 2026-11-11, 150 edits per arm).  A three-way disjunction is what an
    # NLI cross-encoder handles worst, and the replacement is weaker, hence still truthful.
    "CH5": "a mental health condition", "CH6": "a disease of the nervous system",
    "CH7": "a disease of the eye", "CH8": "a disease of the ear", "CH9": "a disease of the circulatory system",
    "CH10": "a disease of the respiratory system", "CH11": "a disease of the digestive system",
    "CH12": "a disease of the skin", "CH13": "a disease of the musculoskeletal system",
    "CH14": "a disease of the genitourinary system", "CH15": "a matter of pregnancy or childbirth",
    "CH16": "a condition originating in the perinatal period",
    "CH17": "a congenital malformation or chromosomal abnormality",
    "CH18": "a symptom, sign or abnormal clinical finding", "CH19": "bodily harm",
    "CH20": "an external cause of injury", "CH21": "a contact with health services",
    "CH22": "a health matter of a special category",
}
# A super-chapter layer above the ICD chapters (added 2026-11-11).  Without it every chapter-level value
# sits directly under ⊤ and has no truthful generalization but ⊤, so 15 of HEALTH's 74 values — 47.2% of
# the prior mass, including the ρ_min-setting CH21 — could only ever be suppressed.  That is a property of
# the lattice, not of any mechanism, and it was inflating HEALTH's suppression figures.
#
# The grouping is ICD-10's own top-level division of its chapters: I–XVII are diseases and disorders,
# XVIII is symptoms/signs/abnormal findings not elsewhere classified, XIX–XX are injury, poisoning and
# their external causes, XXI is factors influencing health status and contact with services, XXII is the
# special-purpose U codes.
#
# XVIII, XXI and XXII were grouped together at first ("GRPfinding"), on the reasoning that all three are
# explicitly *non-diagnostic* residual categories.  The two-arm bake-off killed it (2026-11-11): every
# candidate phrase scored a **negative** margin, best -0.067, because what the group has in common is only
# "not a diagnosis" and the one-noun-phrase ways of saying that — "a health-related finding or
# circumstance", "a health-related circumstance" — are *truthfully* entailed by diseases and injuries too
# (a broken leg is a health-related circumstance), so the phrase does not identify the group.  A stronger
# entailment model would make that worse, not better, since the false arm is semantically correct.  A node
# the gate cannot tell from ⊤ is ⊤ in any text release, so it is gone: CH18, CH21 and CH22 attach straight
# to the top.  The cost is that those three chapter-level values are stuck again (18.4% of HEALTH's prior
# mass, suppression at room 0.35 reading Det 12.2% → RTG 4.1% instead of 20.3% → 1.4%); the gain is that
# every node left in the lattice is one the pipeline can actually say.  Their *blocks* are unaffected —
# they still generalize to their own chapter, which the gate does accept (CH18 54.5%, CH21 margin +0.267).
ICD_GROUP_OF = {
    **{f"CH{i}": "GRPdisease" for i in range(1, 18)},
    "CH19": "GRPinjury", "CH20": "GRPinjury",
}
# Phrases chosen by ``experiments/phrase_bakeoff.py`` (two arms: the gate must accept when the value lies
# under the node and reject when it does not, so a phrase cannot win by being vague).  Run of 2026-11-11,
# 150 edits per arm: GRPdisease keeps its phrase (margin +0.407, beating "a medical condition" whose recall
# is higher at 0.807 but whose false arm is 0.680 — vague, not better).  GRPinjury's chapter-title phrase
# scored recall 0.113 / margin +0.033; "an injury or its cause" has the same cover with no comma list and
# scores 0.680 / +0.513.
# Round 2 of the bake-off (2026-11-11, 150 edits per arm).  GRPinjury's round-1 phrase "an injury or its
# cause" was *untruthful*: icd:T80-T88 "a complication of surgical or medical care" sits under icd:CH19
# under this node and is neither an injury nor the cause of one.  "harm or its cause" ties it on margin
# (+0.513) with higher recall (0.720 vs 0.680) and is truthful for the whole pre-image, CH20's causes
# (a fall, a legal intervention or operation of war) included.
# The health-care artefact branch (``rtg.text.normalize.care_kind``): a medicine, a provider, a document,
# a disability matter.  These are in HEALTH on purpose — naming Alimta in a judgment points at mesothelioma
# as surely as naming the disease does — but they are not conditions, so the ICD tree has no truthful slot
# for them and they used to be dumped in the Z codes.  ``care:ANY`` is the parent of the three recognised
# kinds and also the value an unrecognised artefact takes, a drug brand name above all.
CARE_TOP = "care:ANY"
CARE_PHRASE = {
    "care:ANY": "a health-care matter",
    "care:provider": "a health-care provider",
    "care:document": "a medical document",
    "care:disability": "a disability matter",
}

ICD_GROUP_PHRASE = {
    "GRPdisease": "a disease or disorder",
    "GRPinjury": "harm or its cause",
}
# Title → bare singular noun phrase (the article is added afterwards).  Applied in order; first match wins.
ICD_RULES: List[Tuple[str, str]] = [
    (r"^Persons encountering health services in other circumstances$",
     "contact with health services in other circumstances"),
    (r"^Persons encountering health services for (.+)$", "contact with health services for {0}"),
    (r"^Persons with potential health hazards related to (.+)$", "health hazard related to {0}"),
    (r"^Encounters for (?:other specific )?health care$", "contact with health services for specific care"),
    (r"^(?:Other,? )?Injuries to (.+)$", "injury to {0}"),
    (r"^Injuries involving (.+)$", "injury involving {0}"),
    (r"^Injury of (.+)$", "injury of {0}"),
    (r"^(?:Other,? )?Symptoms and signs involving (.+)$", "symptom or sign involving {0}"),
    (r"^(?:Other,? )?Malignant neoplasms of (.+)$", "malignant neoplasm of {0}"),
    (r"^(?:Other,? )?Congenital malformations of (.+)$", "congenital malformation of {0}"),
    (r"^(?:Other,? )?Complications of (.+)$", "complication of {0}"),
    (r"^(?:Other,? )?Infections of (.+)$", "infection of {0}"),
    (r"^(?:Other,? )?Diseases of (.+)$", "disease of {0}"),
    (r"^(?:Other,? )?Disorders of (.+)$", "disorder of {0}"),
    (r"^(.+) disorders$", "{0} disorder"),
    (r"^(.+) diseases$", "{0} disease"),
    (r"^(.+) deficiencies$", "{0} deficiency"),
]
# Titles a rule cannot reach or would render badly (every one build uses; see r1_render_review.csv).  A
# phrase starting with "~" takes no article (a mass noun).
ICD_PHRASE = {
    "T07-T88": "an injury or poisoning", "R50-R69": "a general symptom or sign",
    "F70-F79": "an intellectual disability",
    "M26-M27": "a dentofacial anomaly or other disorder of the jaw",
    "F01-F09": "a mental disorder due to a physiological condition",
    "F10-F19": "a mental or behavioural disorder due to psychoactive substance use",
    "F20-F29": "a schizophrenic, delusional or other non-mood psychotic disorder",
    "F30-F39": "a mood disorder",
    # the ICD block title is "Neurotic, stress-related and somatoform disorders"; the three-way
    # comma list scored recall 0.176 / margin +0.136 and its own title head scores 0.765 / +0.671
    # (bake-off round 2).  "a stress-related or anxiety disorder" scored higher still (+0.764) and is
    # untruthful — a dissociative or somatoform disorder is neither — so it cannot win.
    "F40-F48": "a neurotic or stress-related disorder",
    "F50-F59": "a behavioural syndrome associated with physiological disturbances",
    "M60-M79": "a soft tissue disorder", "M95": "a disorder of the musculoskeletal system",
    "M30-M36": "a systemic connective tissue disorder", "M60-M63": "a disorder of the muscles",
    "C45-C49": "a malignant neoplasm of mesothelial or soft tissue",
    "G50-G59": "a nerve, nerve root or plexus disorder",
    "G60-G65": "a polyneuropathy or other disorder of the peripheral nervous system",
    "G40-G47": "an episodic or paroxysmal disorder", "L20-L30": "a dermatitis or eczema",
    "W00-W19": "a slip, trip or fall", "G80-G83": "a cerebral palsy or other paralytic syndrome",
    "B20": "~human immunodeficiency virus disease", "B15-B19": "~viral hepatitis",
    "T14": "an injury of an unspecified body region",
    "T20-T25": "a burn or corrosion of the body surface", "QA0": "a genetic disorder",
    "F99": "an unspecified mental disorder", "J60-J70": "a lung disease due to an external agent",
    "T66-T78": "an effect of an external cause", "O94-O9A": "an obstetric condition",
    "V40-V49": "an injury as a car occupant in a transport accident",
    "Y35-Y38": "a legal intervention or operation of war", "T79": "an early complication of trauma",
    "I30-I5A": "a form of heart disease", "J40-J4A": "a chronic lower respiratory disease",
    "I20-I25": "an ischemic heart disease", "I60-I69": "a cerebrovascular disease",
    "E15-E16": "a disorder of glucose regulation", "E50-E64": "a nutritional deficiency",
    "K55-K64": "a disease of the intestines",
    "N80-N98": "a noninflammatory disorder of the female genital tract",
    "D65-D69": "a coagulation defect or other haemorrhagic condition",
    "T80-T88": "a complication of surgical or medical care",
    "S30-S39": "an injury to the abdomen, lower back or pelvis",
    "R40-R46": "a symptom or sign involving cognition, perception or emotional state",
    "R25-R29": "a symptom or sign involving the nervous or musculoskeletal system",
    "Z00-Z13": "a medical examination",
}
TOP = {"HEALTH": ("top:health", "a health matter"), "ORG": ("top:org", "an organisation"),
       "OCCUPATION": ("top:occupation", "an occupation"), "LOC": ("top:place", "a place"),
       "NATIONALITY": ("top:country", "a country")}


def _clean(group: str) -> str:
    """A captured part of a title, fit to sit inside a noun phrase."""
    g = re.sub(r"^(?:Other,?|Certain)\s+", "", group.strip())
    g = re.sub(r"\s*\[[^]]*\]", "", g)                     # "Mood [affective]" → "Mood"
    return (g[0].lower() + g[1:]) if g and not g[:2].isupper() else g


def with_article(bare: str) -> str:
    """"injury to the head" -> "an injury to the head"; a leading "~" means a mass noun, no article."""
    if bare.startswith("~"):
        return bare[1:]
    return ("an " if bare[:1].lower() in "aeiou" else "a ") + bare


def icd_phrase(code: str, title: str) -> Tuple[str, str]:
    """(phrase, how) for an ICD block: a hand entry, a rule, or the title itself (flagged for review)."""
    if code in ICD_PHRASE:                              # hand entries already carry their article
        ph = ICD_PHRASE[code]
        return (ph[1:] if ph.startswith("~") else ph), "hand"
    for pat, tmpl in ICD_RULES:
        m = re.match(pat, title, re.I)      # titles vary: "Other disorders" as well as "Disorders"
        if m:
            return with_article(tmpl.format(*[_clean(g) for g in m.groups()])), "rule"
    return _clean(title), "TITLE — needs a phrase"


# --------------------------------------------------------------------------------------------------- input
def check_distinct(name: str, lat, render: Dict[str, str]) -> None:
    """Two nodes rendering to one string would break the posterior analysis (§4.3)."""
    by = collections.defaultdict(list)
    for n in lat.nodes:
        by[render[n].strip().lower()].append(n)
    clash = {ph: ns for ph, ns in by.items() if len(ns) > 1}
    if clash:
        lines = "; ".join(f"{ph!r} <- {ns}" for ph, ns in list(clash.items())[:6])
        raise ValueError(f"{name}: {len(clash)} render phrase(s) used by more than one node: {lines}")


def build_items(instance: str = "r1-build") -> List[Dict]:
    path = NORM / instance / "normalized.jsonl"
    docs = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    return [{**it, "doc_id": d["doc_id"]} for d in docs for it in d["items"]]


class EntityCounts(collections.Counter):
    """One count per (document, value): the unit common random numbers draw r for, §4.7's "entity".

    The normaliser yields one item per distinct expression of a document, so "the Court of Appeal" and
    "the Constitutional Court" in one judgment were two counts of orgtype:court.  That prior was neither the
    entity's nor the mention's: on build max π of ORG was 0.455 against an entity share of 0.242, which made
    ρ_min 0.455, so every ρ below that was silently solved at 0.455 (decided 2026-10-30).
    """

    def __init__(self):
        super().__init__()
        self.seen = set()

    def add(self, it: Dict, v: str) -> None:
        key = (it.get("doc_id", id(it)), v)
        if key not in self.seen:
            self.seen.add(key)
            self[v] += 1


def prior_from_render(edits_path, out: Path = OUT, alpha: float = PRIOR_ALPHA) -> Dict[str, Tuple[float, float]]:
    """Recount every R1 lattice's prior over the entities a render released, and leave the rest of the file.

    That is the population the certificate is read on, and it is smaller than the normaliser's: 41% of LOC's
    entities never reach the text as a span of their own, because every span of theirs lies inside a longer
    one (665 of the 669 lost, mostly ORG: "Bludenz" in "the Bludenz District Administrative Authority").  It
    does not depend on q, so any render
    of the instance gives the same counts.  α = 0.01 and not ½: ½ over 507 LOC values is 22% of the mass, it
    only ever pulls a max posterior down, and the LP stays exact at 0.01 (decided 2026-10-30).

    Returns family → (old, new) max π.
    """
    from .lattice import Lattice
    from .text.channel import entities

    files = {d["family"]: (p, d) for p in sorted(out.glob("r1_*.json"))
             if ".gold" not in p.name for d in [json.loads(p.read_text())]}
    lattices = {fam: Lattice.from_json(d) for fam, (_p, d) in files.items()}
    ents, _report = entities(edits_path, lattices)
    report = {}
    for fam, (path, d) in files.items():
        counts = collections.Counter(e.value for e in ents if e.family == fam)
        old = max(d["prior"].values())
        d["prior"] = smoothed_prior(counts, lattices[fam].values, alpha)
        d["prior_source"] = f"entities of {Path(edits_path).name}, α = {alpha}"
        path.write_text(json.dumps(d, ensure_ascii=False, indent=1))
        report[fam] = (old, max(d["prior"].values()))
    return report


# ------------------------------------------------------------------------------------------------ lattices
def _chain_to(chapter: str, top: str, render: dict) -> list:
    """What stands above an ICD chapter: its super-chapter group then ⊤, or ⊤ alone when it has no group.

    CH18/CH21/CH22 have no group on purpose — see ``ICD_GROUP_OF`` — so they must not be given one here.
    """
    grp_name = ICD_GROUP_OF.get(chapter)
    if grp_name is None:
        return [top]
    grp = f"icd:{grp_name}"
    render[grp] = ICD_GROUP_PHRASE[grp_name]
    return [grp, top]


def health_lattice(items) -> Tuple:
    from .text.normalize import icd_chapter
    from .text.taxonomies import icd10_blocks

    top, phrase = TOP["HEALTH"]
    blocks = {b["id"]: b for b in icd10_blocks()}
    paths, counts, render, review = {}, EntityCounts(), {top: phrase}, []
    for it in items:
        v = it.get("value")
        if it["family"] != "HEALTH" or not v:
            continue
        if v.startswith("care:"):                           # the artefact branch, not the ICD tree
            if v == CARE_TOP:
                node, chain = CARE_TOP, [top]
            else:
                node, chain = v, [CARE_TOP, top]
            render[node] = CARE_PHRASE[node]
            render[CARE_TOP] = CARE_PHRASE[CARE_TOP]
            paths[node] = chain
            counts.add(it, node)
            continue
        code = v[4:]
        if code == "ANY":                                   # the normalizer could place it no further
            node, chain = top, []
        elif code.startswith("CH"):
            node, chain = f"icd:{code}", _chain_to(code, top, render)
            render[node] = ICD_CHAPTER_PHRASE[code]
        else:
            b = blocks[code]
            ch = icd_chapter(b)
            above = _chain_to(ch, top, render)
            if b["title"].strip().lower() == b["chapter_title"].strip().lower():
                # the block says exactly what its chapter says (T07-T88): it is that chapter node (§4.3)
                node, chain = f"icd:{ch}", above
                render[node] = ICD_CHAPTER_PHRASE[ch]
                paths[node] = chain
                counts.add(it, node)
                continue
            node, chain = f"icd:{code}", [f"icd:{ch}"] + above
            ph, how = icd_phrase(code, b["title"])
            render[node], render[f"icd:{ch}"] = ph, ICD_CHAPTER_PHRASE[ch]
            review.append((node, b["title"], ph, how))
        paths[node] = chain
        counts.add(it, node)
    def _health_level(n):
        if n.startswith("care:"):
            # same scale as the ICD side: a recognised kind is as specific as a chapter (1), care:ANY is a
            # group (2).  So an artefact costs the same as a condition of comparable coarseness.
            return 2 if n == CARE_TOP else 1
        # ``typed_lattice`` takes the level as the node's *cost*, i.e. absolute coarseness, not a distance
        # from ⊤.  So CH18/CH21/CH22 keeping level 1 while sitting directly under level 3 is correct and
        # not an off-by-one: publishing a chapter is chapter-specific however many edges are above it, and
        # a chapter must cost the same whether or not its chapter happens to have a super-chapter group.
        if n == top:
            return 3
        tail = n[4:]
        if tail.startswith("GRP"):
            return 2
        return 1 if tail.startswith("CH") else 0
    level = {n: _health_level(n) for v, c in paths.items() for n in [v] + c}
    lat = typed_lattice(paths, level)
    s = {n: float(n.startswith("icd:") and (n[4:] == "CH5" or blocks.get(n[4:], {}).get("chapter") == "chapter 5"))
         for n in lat.values}
    return lat, render, smoothed_prior(counts, lat.values), review, s


def org_lattice(items) -> Tuple:
    from .text.taxonomies import ORG_GROUPS

    top, phrase = TOP["ORG"]
    group_of = {t: g for g, ts in ORG_GROUPS.items() for t in ts}
    paths, counts = {}, EntityCounts()
    for it in items:
        v = it.get("value")
        if it["family"] != "ORG" or not v:
            continue
        t = v[8:]
        paths[v] = [f"group:{group_of[t]}", top]
        counts.add(it, v)
    level = {n: (2 if n == top else 1 if n.startswith("group:") else 0) for v, c in paths.items() for n in [v] + c}
    lat = typed_lattice(paths, level)
    render = {top: phrase}
    render.update({n: ORG_PHRASE[n[8:]] for n in lat.nodes if n.startswith("orgtype:")})
    render.update({n: n[6:] for n in lat.nodes if n.startswith("group:")})
    return lat, render, smoothed_prior(counts, lat.values)


def occupation_lattice(items) -> Tuple:
    from .text.taxonomies import NOT_IN_WORK, isco_groups

    top, phrase = TOP["OCCUPATION"]
    sub, major = isco_groups()
    paths, counts = {}, EntityCounts()
    for it in items:
        v = it.get("value")
        if it["family"] != "OCCUPATION" or not v:
            continue
        code = v[5:]
        paths[v] = [top] if code == NOT_IN_WORK else [f"isco:{code[0]}", top]
        counts.add(it, v)
    level = {n: (2 if n == top else 1 if len(n) == 6 else 0) for v, c in paths.items() for n in [v] + c}
    lat = typed_lattice(paths, level)
    render = {top: phrase, f"isco:{NOT_IN_WORK}": "a person not in work"}
    render.update({n: ISCO_PHRASE[n[5:]] for n in lat.nodes if n.startswith("isco:") and n[5:] in ISCO_PHRASE})
    s = {n: float(n == f"isco:{NOT_IN_WORK}") for n in lat.values}
    assert set(sub) >= {n[5:] for n in lat.values if n[5:] != NOT_IN_WORK}
    assert set(major) >= {n[5:] for n in lat.nodes if len(n) == 6}
    return lat, render, smoothed_prior(counts, lat.values), s


def hand_lattice(items, family: str) -> Tuple:
    """ETHNIC or POLITICS from the hand tables of rtg/text/art9_values.py: value → family → ⊤.  The predicate
    s of POLITICS is "banned in the respondent state" (a draft: see that module)."""
    from .text import art9_values as A

    top = A.ETHNIC_TOP if family == "ETHNIC" else A.POLITICS_TOP
    paths, counts, oov = {}, EntityCounts(), 0
    for it in items:
        if it["family"] != family:
            continue
        v = it.get("value")
        if not v:
            oov += 1
            continue
        paths[v] = A.chain_of(family, v)
        counts.add(it, v)
    fams = A.families(family)
    level = {n: (2 if n == top else 1 if n in fams else 0) for v, c in paths.items() for n in [v] + c}
    lat = typed_lattice(paths, level)
    render = {n: n for n in lat.nodes}                  # the values and the family phrases read as they are
    s = {v: float(A.banned(v)) for v in lat.values} if family == "POLITICS" else None
    return lat, render, smoothed_prior(counts, lat.values), oov, s


def geo_lattice(items, family: str) -> Tuple:
    """LOC (place → country → …) or NATIONALITY (country → …), both over the M49 chain."""
    top, phrase = TOP[family]
    m49, countries = m49_table(), json.loads((GEO / "wikidata_countries.json").read_text())
    base = geo_render(m49, countries, phrase, top)
    rows, names, oov = [], collections.defaultdict(collections.Counter), 0
    for it in items:
        v = it.get("value")
        if it["family"] != family or not v:
            continue
        iso = v[8:] if v.startswith("country:") else it.get("country")
        if not iso or iso not in m49:
            oov += 1
            continue
        rows.append((v, iso, it))
        if not v.startswith("country:"):
            names[v][(it.get("name") or "").strip()] += 1
    name_of = {v: c.most_common(1)[0][0] for v, c in names.items()}
    paths, counts, render = {}, EntityCounts(), {}
    for v, iso, it in rows:
        # A place named after its own country is that country node, not a second node with the same phrase
        # (§4.3; build 2026-10-30: Gibraltar the city and Gibraltar the country).
        if not v.startswith("country:") and name_of.get(v, "").lower() == base[f"country:{iso}"].strip().lower():
            v = f"country:{iso}"
        if v.startswith("country:"):
            paths[v] = geo_chain(iso, m49, top)
        else:
            paths[v] = [f"country:{iso}"] + geo_chain(iso, m49, top)
            render[v] = name_of.get(v) or v
        counts.add(it, v)
    level = {n: GEO_LEVEL[n.split(":")[0]] for v, c in paths.items() for n in [v] + c}
    lat = typed_lattice(paths, level)
    return lat, {**base, **render}, smoothed_prior(counts, lat.values), oov


# ----------------------------------------------------------------------------- ETHNIC / POLITICS review
def draft(items, family: str, path: Path) -> Path:
    """Every build expression of a hand-built family with the value rtg/text/art9_values.py gives it, for
    review.  "banned" is the draft predicate s of POLITICS and needs a cited public list before the prereg."""
    from .text import art9_values as A

    counts = collections.Counter(it["expr"].strip() for it in items if it["family"] == family)
    # the expressions this family lost to §2.1, so the review sees them too
    extra = collections.Counter(it["expr"].strip() for it in items
                                if family == "ETHNIC" and it.get("how") == "rule over ETHNIC")
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["expression", "mentions", "value", "ideological family" if family == "POLITICS" else "branch",
                    "banned (draft)", "your change"])
        for e, n in counts.most_common():
            if A.wrong_label(family, e):
                w.writerow([e, n, "", "— not of this family, re-routed by the NOT list", "", ""])
                continue
            v = A.value_of(family, e)
            if v is None:
                w.writerow([e, n, "", "— no value, released as ⊤", "", ""])
                continue
            fam = A.chain_of(family, v)[0]
            ban = "yes" if family == "POLITICS" and A.banned(v) else ""
            w.writerow([e, n, v, "(the value is the family itself)" if fam == v else fam, ban, ""])
        for e, n in extra.most_common():
            w.writerow([e, n, "", "— a bare nationality, sent to NATIONALITY (§2.1)", "", ""])
    return path


def banned_review(path: Path) -> Path:
    """One row per POLITICS value: the draft predicate s and where its flag comes from."""
    from .text import art9_values as A

    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["value", "ideological family", "banned (draft)", "source", "your correction"])
        for v, (_keys, fam, ban) in A.POLITICS.items():
            w.writerow([v, fam, "yes" if ban else "", A.BANNED_SOURCE.get(v, ""), ""])
    return path


# ------------------------------------------------------------------------------------------------------ CLI
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--instance", default="r1-build")
    ap.add_argument("--draft", action="store_true", help="write the ETHNIC/POLITICS drafts and stop")
    ap.add_argument("--prior-from", default=None, metavar="EDITS",
                    help="recount every prior over the entities of this render's edit file and stop")
    args = ap.parse_args()
    if args.prior_from:
        for fam, (old, new) in prior_from_render(args.prior_from).items():
            print(f"[lattices_r1] {fam}: max π {old:.3f} → {new:.3f}")
        return
    items = build_items(args.instance)
    if args.draft:
        for fam in ("ETHNIC", "POLITICS"):
            p = draft(items, fam, OUT / f"draft_{fam.lower()}.csv")
            n = sum(1 for _ in open(p, encoding="utf-8")) - 1
            print(f"[lattices_r1] {fam}: {n} expressions → {p}")
        from .text import art9_values as A

        p = banned_review(OUT / "politics_banned.csv")
        un = A.banned_unsourced()
        print(f"[lattices_r1] predicate s of POLITICS → {p}")
        print(f"[lattices_r1] {len(A.BANNED_SOURCE)} of {len(A.BANNED_SOURCE) + len(un)} banned flags have a "
              f"source; still to cite: {', '.join(un)}")
        return

    rows, review = [], []
    lat, render, prior, rev, s = health_lattice(items)
    check_distinct("r1_health", lat, render)
    save("r1_health", lat, render, prior, "HEALTH", "ICD-10-CM 2026 block → chapter (Qwen2.5-32B mapping)")
    rows.append(("r1_health", lat, prior, sum(s.values()), 0))
    review += rev
    lat, render, prior = org_lattice(items)
    check_distinct("r1_org", lat, render)
    save("r1_org", lat, render, prior, "ORG", "organisation types of rtg/text/taxonomies.py (Qwen2.5-32B)")
    rows.append(("r1_org", lat, prior, 0, 0))
    lat, render, prior, s = occupation_lattice(items)
    check_distinct("r1_occupation", lat, render)
    save("r1_occupation", lat, render, prior, "OCCUPATION", "ISCO-08 sub-major → major (Qwen2.5-32B)")
    rows.append(("r1_occupation", lat, prior, sum(s.values()), 0))
    for fam, name in (("ETHNIC", "r1_ethnic"), ("POLITICS", "r1_politics")):
        lat, render, prior, oov, sp = hand_lattice(items, fam)
        check_distinct(name, lat, render)
        save(name, lat, render, prior, fam, "hand table of rtg/text/art9_values.py (build expressions)")
        rows.append((name, lat, prior, sum(sp.values()) if sp else 0, oov))
    for fam, name in (("LOC", "r1_location"), ("NATIONALITY", "r1_nationality")):
        lat, render, prior, oov = geo_lattice(items, fam)
        check_distinct(name, lat, render)
        save(name, lat, render, prior, fam, "GeoNames + Wikidata countries + UN M49")
        rows.append((name, lat, prior, 0, oov))

    with open(OUT / "r1_render_review.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["node", "ICD-10-CM title", "render phrase", "source"])
        for r in sorted(set(review)):
            w.writerow(r)
    need = len({r[0] for r in review if r[3].startswith("TITLE")})
    print("| file | |V| | nodes | max π | s-nodes | OOV |")
    print("|---|---|---|---|---|---|")
    for name, lat, prior, ns, oov in rows:
        print(f"| `{name}.json` | {len(lat.values)} | {len(lat.nodes)} | {max(prior.values()):.3f} | "
              f"{ns or '—'} | {oov} |")
    from .text import art9_values as A

    un = A.banned_unsourced()
    if un:
        print(f"\nWARNING  predicate s of r1_politics is a draft: {len(un)} of "
              f"{len(un) + len(A.BANNED_SOURCE)} banned flags have no citation "
              f"({', '.join(un[:6])}{'…' if len(un) > 6 else ''}). §4.3 wants a public list in the prereg.")
    else:
        print(f"\n[lattices_r1] predicate s of r1_politics: {len(A.BANNED_SOURCE)} values, every one cited "
              f"to a dated public instrument; {len(A.BANNED_DROPPED)} hand flags were looked up and "
              f"dropped on the record (art9_values.BANNED_DROPPED).")
    print(f"\nrender phrases to check: {len({r[0] for r in review})} ICD blocks, {need} still the bare title "
          f"→ {OUT / 'r1_render_review.csv'}")


if __name__ == "__main__":
    main()
