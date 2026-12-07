"""Value taxonomies for the model-mapped families (docs/experiments.md §4.3).

HEALTH      ICD-10-CM 2026 (CDC/NCHS, public domain): block (e.g. "S00-S09 Injuries to the head") → chapter →
            "a health matter".  data/taxonomies/raw/icd10cm-tabular-2026.xml.
OCCUPATION  ISCO-08 (ILO): sub-major group (43) → major group (10) → "an occupation", plus the branch
            "not in work" (unemployed, retired, student, homemaker).  data/taxonomies/raw/isco08_structure_en.xlsx.
ORG         our own types (§4.3 list, extended): type → group (public authority, civil society, private
            company, education or health institution) → "an organisation".
R2 OCCUP.   DBpedia classes of DB-Bio (l3 → l2), in rtg.data.dbbio.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Tuple

RAW = Path(__file__).resolve().parents[2] / "data" / "taxonomies" / "raw"
ICD_XML = RAW / "icd10cm-tabular-2026.xml"
ISCO_XLSX = RAW / "isco08_structure_en.xlsx"
NOT_IN_WORK = "NIW"

# An international organisation and a media outlet used to sit under "a civil-society organisation", which
# made the render say the European Union and a state broadcaster were civil society — not a true
# generalisation, and the NLI gate of §4.4 caught it on build (2026-10-30).  Each has its own group now.
ORG_GROUPS = {
    "a public authority": ["court", "prosecution service", "police or gendarmerie", "prison or detention facility",
                           "armed forces", "ministry or central government", "parliament",
                           "local or regional government", "other public body"],
    "an intergovernmental body": ["international organisation"],
    "a civil-society organisation": ["political party or movement", "trade union", "religious organisation",
                                     "non-governmental organisation"],
    "a media organisation": ["media outlet"],
    "a private company": ["company"],
    "an education or health institution": ["school or university", "hospital or health institution"],
}
ORG_TYPES = [t for ts in ORG_GROUPS.values() for t in ts]


@lru_cache(maxsize=1)
def icd10_blocks() -> List[Dict[str, str]]:
    """[{id, title, chapter, chapter_title}] — the sections of the ICD-10-CM tabular list (297)."""
    root = ET.parse(ICD_XML).getroot()
    out = []
    for ch in root.findall("chapter"):
        num, ch_title = ch.findtext("name"), ch.findtext("desc")
        for sec in ch.findall("section"):
            title = sec.findtext("desc") or ""
            title = title.rsplit(" (", 1)[0] if title.endswith(")") else title   # drop the trailing "(A00-A09)"
            out.append({"id": sec.get("id"), "title": title, "chapter": f"chapter {num}",
                        "chapter_title": ch_title.rsplit(" (", 1)[0]})
    return out


@lru_cache(maxsize=1)
def isco_groups() -> Tuple[Dict[str, str], Dict[str, str]]:
    """(sub-major code → title, major code → title), e.g. ("26", "Legal, social and cultural professionals")."""
    import pandas as pd

    df = pd.read_excel(ISCO_XLSX, sheet_name=0, dtype=str)
    major = {r["ISCO 08 Code"]: r["Title EN"].strip() for _, r in df.iterrows() if r["Level"] == "1"}
    sub = {r["ISCO 08 Code"]: r["Title EN"].strip() for _, r in df.iterrows() if r["Level"] == "2"}
    return sub, major


@lru_cache(maxsize=1)
def isco_minor() -> Dict[str, List[str]]:
    """Sub-major code → titles of its minor groups (130 in all), e.g. "26" → [..., "Authors, Journalists and
    Linguists", ...]: what the model needs to see to place a job in a sub-major group."""
    import pandas as pd

    df = pd.read_excel(ISCO_XLSX, sheet_name=0, dtype=str)
    out: Dict[str, List[str]] = {}
    for _, r in df.iterrows():
        if r["Level"] == "3":
            out.setdefault(r["ISCO 08 Code"][:2], []).append(r["Title EN"].strip())
    return out
