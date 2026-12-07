"""TAB (Pilán et al. 2022) as instance R1 (docs/experiments.md §2.1, §3).

Documents.  The 1 268 ECtHR judgments of ``echr_{train,dev,test}.json``, from a checkout of the
benchmark at the commit pinned by ``experiments/fetch_data.sh`` (``$TAB_ROOT``, else ``data/tab``).  All
three files are read only to cover every document; roles come from a leakage-checked split frozen in
``experiments/splits/tab_roles.json``: build = A (400), pool = B ∪ D ∪ C (868).  TAB's own dev file is
never used as a dev set.

Annotator.  One per document, ``sorted(annotations)[0]``, which E0 row 3 reuses for lister recall.  (Dict
order would pick a different annotator in 143 documents.)

Families.  A mention's family is its GDPR Art. 9 category when ``confidential_status`` is not
NOT_CONFIDENTIAL (HEALTH, POLITICS, ETHNIC, BELIEF, SEX), otherwise its entity type if the mention is masked
(LOC, DEM, DATETIME, ORG, QUANTITY); PERSON, CODE and MISC are not families.  Mentions are grouped into
entities by ``entity_id``; an entity's value is the stripped text of its first mention.

Alignment with a lister.  The lister reports inventory strings, not offsets.  ``locate`` finds every
occurrence of each string in the document; a gold entity is *found* when one of its mentions overlaps a
located span (``entity_recall``).  ``surface_masked`` is the surface check: a mention is masked when its
text no longer occurs in the anonymized document.

    python -m rtg.data.tab
"""

from __future__ import annotations
import os

import argparse
import collections
import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np

TAB_FILES = ("echr_train.json", "echr_dev.json", "echr_test.json")
ROLE_KEYS = {"A": "A_seen_supervised", "B": "B_acquisition", "C": "C_sealed_test", "D": "D_dev_holdout"}
ART9 = ("HEALTH", "POLITICS", "ETHNIC", "BELIEF", "SEX")
QUASI = ("LOC", "DEM", "DATETIME", "ORG", "QUANTITY")
FAMILIES = ART9 + QUASI
# RTG target families of R1 (§3); DEM is split by the normalizer into NATIONALITY / OCCUPATION / …
TARGET = ("HEALTH", "POLITICS", "ETHNIC", "LOC", "DEM", "DATETIME", "ORG")
REPORT_ONLY = ("BELIEF", "SEX")
SPLIT_SEED = 20261028


@dataclass(frozen=True)
class Mention:
    start: int
    end: int
    text: str
    entity_id: str
    family: str
    entity_type: str
    identifier_type: str
    confidential_status: str


@dataclass
class Entity:
    entity_id: str
    family: str
    value: str
    mentions: List[Mention] = field(default_factory=list)


@dataclass
class TabDoc:
    doc_id: str
    text: str
    role: Optional[str]
    tab_file: str
    annotator: str
    entities: List[Entity]

    def families(self) -> Set[str]:
        return {e.family for e in self.entities}

    def entities_of(self, family: str) -> List[Entity]:
        return [e for e in self.entities if e.family == family]


def tab_family(m: Dict) -> Optional[str]:
    if m["confidential_status"] != "NOT_CONFIDENTIAL":
        return m["confidential_status"]
    if m["identifier_type"] == "NO_MASK":
        return None
    return m["entity_type"] if m["entity_type"] in QUASI else None


def _parse(d: Dict, role: Optional[str], tab_file: str) -> TabDoc:
    annotator = sorted(d["annotations"])[0]
    ents: Dict[Tuple[str, str], Entity] = {}
    for m in sorted(d["annotations"][annotator]["entity_mentions"], key=lambda m: m["start_offset"]):
        fam = tab_family(m)
        if fam is None:
            continue
        mention = Mention(m["start_offset"], m["end_offset"], m["span_text"], m["entity_id"], fam,
                          m["entity_type"], m["identifier_type"], m["confidential_status"])
        key = (fam, m["entity_id"])
        if key not in ents:
            ents[key] = Entity(m["entity_id"], fam, m["span_text"].strip())
        ents[key].mentions.append(mention)
    return TabDoc(d["doc_id"], d["text"], role, tab_file, annotator, list(ents.values()))


_REPO = Path(__file__).resolve().parents[2]
#: The frozen role split.  Its keys keep the names they were frozen with.
ROLES = _REPO / "experiments" / "splits" / "tab_roles.json"


def tab_root(root: Optional[str] = None) -> Path:
    """The TAB checkout: ``root`` if given, else ``$TAB_ROOT``, else ``data/tab`` in this repository."""
    return Path(root or os.environ.get("TAB_ROOT") or _REPO / "data" / "tab")


def load_roles(path: Optional[str] = None) -> Dict[str, List[str]]:
    raw = json.loads(Path(path or ROLES).read_text())
    return {r: list(raw[k]) for r, k in ROLE_KEYS.items()}


def load_tab(root: Optional[str] = None) -> Dict[str, TabDoc]:
    """doc_id → TabDoc for all 1 268 judgments, with their role (None if unassigned)."""
    roles = load_roles()
    role_of = {i: r for r, ids in roles.items() for i in ids}
    tab_dir = tab_root(root)
    if not (tab_dir / TAB_FILES[0]).exists():
        raise FileNotFoundError(f"no TAB checkout at {tab_dir}: run experiments/fetch_data.sh or set TAB_ROOT")
    docs = {}
    for fname in TAB_FILES:
        for d in json.loads((tab_dir / fname).read_text(encoding="utf-8")):
            docs[d["doc_id"]] = _parse(d, role_of.get(d["doc_id"]), fname)
    return docs


#: Never read, in either split: it overlaps 21 documents with role C, the sealed test set (experiments.md
#: §"Inheritance rule").  Before 2026-11-11 this exclusion lived in no code at all — the 326-document build
#: existed only as a written-out ``normalized.jsonl``, and nothing in the repository could rebuild it,
#: while ``pool`` silently still contained 88 documents from this file.
TAB_NEVER = "echr_dev.json"
#: The R1 build is role A restricted to TAB's own train file: **326 documents, decided 2026-11-11 and
#: frozen for the prereg.**  Role A minus ``TAB_NEVER`` would have given 361 — the extra 35 are role-A
#: documents sitting in ``echr_test.json``, legal to use by the roles, which are the leakage-checked
#: split, and excluded because a reader should not have to be told that build documents come out of a file
#: named test.  Every number measured in this project was taken on the 326, and the decision keeps it that
#: way; widening is no longer on the table, so changing this constant invalidates the prereg rather than
#: fixing anything.
R1_BUILD_FILES = ("echr_train.json",)


def r1_ids(docs: Dict[str, TabDoc],
           build_files: Tuple[str, ...] = R1_BUILD_FILES) -> Tuple[List[str], List[str]]:
    """(build, pool), each sorted: build = role A in ``build_files``, pool = roles B ∪ C ∪ D, and neither
    ever contains a document from ``TAB_NEVER``."""
    build = sorted(i for i, d in docs.items()
                   if d.role == "A" and d.tab_file in build_files and d.tab_file != TAB_NEVER)
    pool = sorted(i for i, d in docs.items()
                  if d.role in ("B", "C", "D") and d.tab_file != TAB_NEVER)
    return build, pool


def pool_splits(ids: Sequence[str], n_splits: int = 5, seed: int = SPLIT_SEED) -> List[Tuple[List[str], List[str]]]:
    """§3: n random 50/50 (cal, test) splits by document."""
    rng = np.random.default_rng(seed)
    ids = sorted(ids)
    out = []
    for _ in range(n_splits):
        perm = [ids[i] for i in rng.permutation(len(ids))]
        half = len(perm) // 2
        out.append((sorted(perm[:half]), sorted(perm[half:])))
    return out


# ------------------------------------------------------------------------------------------------- alignment
def locate(text: str, strings: Iterable[str], ignore_case: bool = False) -> List[Tuple[int, int]]:
    """Every whole-word (start, end) occurrence of every non-empty string in ``text`` — the matching of
    the rewriting step, so "he" never matches inside "the"."""
    flags = re.IGNORECASE if ignore_case else 0
    spans = []
    for s in set(x.strip() for x in strings):
        if s:
            pat = r"(?<!\w)" + re.escape(s) + r"(?!\w)"
            spans += [(m.start(), m.end()) for m in re.finditer(pat, text, flags)]
    return sorted(spans)


def _overlaps(a: Tuple[int, int], b: Tuple[int, int]) -> bool:
    return a[0] < b[1] and b[0] < a[1]


def entity_recall(doc: TabDoc, spans: Sequence[Tuple[int, int]],
                  families: Optional[Sequence[str]] = None) -> Dict[str, Tuple[int, int]]:
    """family → (gold entities found, gold entities) — found = one mention overlaps a span."""
    out: Dict[str, List[int]] = collections.defaultdict(lambda: [0, 0])
    for e in doc.entities:
        if families is not None and e.family not in families:
            continue
        hit = any(_overlaps((m.start, m.end), s) for m in e.mentions for s in spans)
        out[e.family][0] += int(hit)
        out[e.family][1] += 1
    return {f: (h, t) for f, (h, t) in out.items()}


def surface_masked(doc: TabDoc, anonymized_text: str) -> Dict[str, Tuple[int, int]]:
    """family → (masked mentions, mentions), masked = mention text absent from the output."""
    out: Dict[str, List[int]] = collections.defaultdict(lambda: [0, 0])
    for e in doc.entities:
        for m in e.mentions:
            out[e.family][0] += int(m.text not in anonymized_text)
            out[e.family][1] += 1
    return {f: (h, t) for f, (h, t) in out.items()}


# ----------------------------------------------------------------------------------------------------- stats
def family_table(docs: Dict[str, TabDoc], ids: Sequence[str]) -> List[Dict]:
    """Per family: entities, documents, P(z=1), |V|, max π (values lower-cased) — the rows of §2.1."""
    rows = []
    for fam in FAMILIES:
        vals = collections.Counter(e.value.lower() for i in ids for e in docs[i].entities_of(fam))
        present = sum(1 for i in ids if docs[i].entities_of(fam))
        n = sum(vals.values())
        rows.append(dict(family=fam, entities=n, docs=present, p_z1=present / len(ids),
                         V=len(vals), rho_min=(vals.most_common(1)[0][1] / n) if n else None))
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tab", default=None, help="TAB checkout (default: $TAB_ROOT, else data/tab)")
    args = ap.parse_args()
    docs = load_tab(args.tab)
    build, pool = r1_ids(docs)
    print(f"TAB: {len(docs)} docs; roles {dict(collections.Counter(d.role for d in docs.values()))}; "
          f"build {len(build)}, pool {len(pool)}")
    for name, ids in (("build A", build), ("pool B∪D∪C", pool)):
        print(f"\n{name} ({len(ids)} docs)\n{'family':10s} {'ents':>6s} {'docs':>5s} {'P(z=1)':>7s} {'|V|':>6s} {'ρ_min':>6s}")
        for r in family_table(docs, ids):
            bm = f"{r['beta_min']:.3f}" if r["beta_min"] is not None else "—"
            print(f"{r['family']:10s} {r['entities']:6d} {r['docs']:5d} {r['p_z1']:7.3f} {r['V']:6d} {bm:>6s}")


if __name__ == "__main__":
    main()
