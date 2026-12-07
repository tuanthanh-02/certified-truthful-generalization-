"""DB-Bio as instance R2 (docs/experiments.md §2.2, §3).

Data.  HF ``gabrielloiseau/DB-Bio`` at revision 1f04654 (Apache-2.0; Yang, Zhu, Gurevych, ACL 2025): 2 420
English Wikipedia biographies with one subject each, train 1 938 / val 243 / test 239.  Gold OCCUPATION is
the DBpedia class ``l3`` with parent ``l2`` (``l1`` is "Agent" everywhere).  Roles: build = train,
pool = val ∪ test.

Sealed documents.  150 documents of a 500-document DB-Bio sample are the sealed test set of a separate
study; their id list, and no text, is kept in ``data/dbbio/sealed_ids.json``.  ``DBBIO-n`` is index n of
train ‖ val ‖ test (checked on the 350 non-sealed documents, 350/350), so the ids map onto this copy
without opening a sealed text.  By default they are left out of R2 altogether (126 would fall in build,
24 in pool), so nothing here reads that sealed test.  Build 1 812, pool 458.

Wikidata enrichment (cached under ``data/dbbio/wikidata/``; the network is touched once).
1. enwiki title → QID through the Wikipedia API (redirects resolved).
2. Person properties by SPARQL: P21 sex, P27 citizenship, P19 birthplace, P569 birth date, P102 party.
3. Value entities (two rounds, so countries of places and parties are covered too): English label and
   aliases, demonyms (P1549), country (P17), continent (P30).

Stated in text.  A value counts for a document only if its label, an alias or (citizenship) a demonym
occurs in the text as a whole word, case-sensitively (Wikipedia capitalises names and demonyms; a
case-insensitive "US" would match the pronoun "us").  A birth decade counts if the birth year occurs.  SEX
is kept for every document, since pronouns state it.

    python -m rtg.data.dbbio --fetch      # once: Wikipedia API + Wikidata SPARQL
    python -m rtg.data.dbbio              # family statistics from the cache
"""

from __future__ import annotations

import argparse
import collections
import json
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

from ..lattice import Lattice

ROOT = Path(__file__).resolve().parents[2] / "data" / "dbbio"
SPLITS = ("train", "val", "test")
SEALED_IDS = str(ROOT / "sealed_ids.json")   # ids only
UA = "rtg-dbbio-enrichment/0.1 (academic research on text anonymization)"
WIKI_API = "https://en.wikipedia.org/w/api.php"
SPARQL = "https://query.wikidata.org/sparql"
PERSON_PROPS = {"P21": "SEX", "P27": "CITIZENSHIP", "P19": "BIRTHPLACE", "P569": "BIRTH_DATE", "P102": "PARTY"}
FAMILIES = ("OCCUPATION", "SEX", "CITIZENSHIP", "BIRTHPLACE", "BIRTH_DECADE", "PARTY")


@dataclass
class Bio:
    idx: int                 # index in train ‖ val ‖ test (= DBBIO-n)
    split: str
    text: str
    l2: str
    l3: str
    label: str               # DB-Bio's readable occupation, e.g. "Chess Player"
    wiki_name: str
    people: str
    qid: Optional[str] = None
    gold: Dict[str, List[Dict]] = field(default_factory=dict)   # family → [{"value", "qid", "stated"}]

    @property
    def doc_id(self) -> str:
        return f"DBBIO-{self.idx:05d}"

    def stated(self, family: str) -> List[Dict]:
        return [g for g in self.gold.get(family, []) if g["stated"]]


def load_dbbio(raw_dir: Path = ROOT / "raw") -> List[Bio]:
    bios, idx = [], 0
    for sp in SPLITS:
        with open(Path(raw_dir) / f"{sp}.jsonl", encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                bios.append(Bio(idx, sp, r["text"], r["l2"], r["l3"], r["label"], r["wiki_name"], r["people"]))
                idx += 1
    return bios


def sealed_idx(path: Optional[str] = None) -> Set[int]:
    """Indices of the sealed DB-Bio documents (ids only; no sealed text is read).  A missing file is
    an error: silently returning nothing would put the sealed documents back into R2."""
    p = Path(path or SEALED_IDS)
    if not p.exists():
        raise FileNotFoundError(f"{p}: needed to keep the sealed DB-Bio documents out of R2")
    return {int(i.split("-")[1]) for i in json.loads(p.read_text())["ids"]}


def r2_split(bios: Sequence[Bio], exclude_sealed: bool = True) -> Tuple[List[Bio], List[Bio]]:
    """(build = train, pool = val ∪ test), minus the sealed documents by default."""
    drop = sealed_idx() if exclude_sealed else set()
    keep = [b for b in bios if b.idx not in drop]
    return [b for b in keep if b.split == "train"], [b for b in keep if b.split in ("val", "test")]


def occupation_lattice(bios: Iterable[Bio]) -> Lattice:
    """DBpedia l3 → l2 → "a person"."""
    paths = {b.l3: [b.l2, "a person"] for b in bios}
    return Lattice.from_value_paths(paths)


# --------------------------------------------------------------------------------------------- Wikidata fetch
def _get(url: str, params: Dict, retries: int = 5) -> Dict:
    import requests

    for attempt in range(retries):
        try:
            r = requests.get(url, params=params, headers={"User-Agent": UA}, timeout=120)
            if r.status_code == 429 or r.status_code >= 500:
                raise RuntimeError(f"HTTP {r.status_code}")
            r.raise_for_status()
            return r.json()
        except Exception:
            if attempt == retries - 1:
                raise
            time.sleep(5 * (attempt + 1))
    raise RuntimeError("unreachable")


def _sparql(query: str) -> List[Dict]:
    time.sleep(1.0)
    return _get(SPARQL, {"query": query, "format": "json"})["results"]["bindings"]


def _q(uri: str) -> str:
    return uri.rsplit("/", 1)[-1]


def fetch_titles(titles: Sequence[str]) -> Dict[str, Optional[str]]:
    """enwiki title (underscores allowed) → QID, following normalisation and redirects."""
    out: Dict[str, Optional[str]] = {}
    for i in range(0, len(titles), 50):
        chunk = list(titles[i:i + 50])
        data = _get(WIKI_API, {"action": "query", "prop": "pageprops", "ppprop": "wikibase_item", "redirects": 1,
                               "titles": "|".join(t.replace("_", " ") for t in chunk), "format": "json"})
        q = data["query"]
        hop = {n["from"]: n["to"] for n in q.get("normalized", [])}
        hop.update({r["from"]: r["to"] for r in q.get("redirects", [])})
        qid = {p["title"]: p.get("pageprops", {}).get("wikibase_item") for p in q.get("pages", {}).values()}
        for t in chunk:
            cur, seen = t.replace("_", " "), set()
            while cur in hop and cur not in seen:
                seen.add(cur)
                cur = hop[cur]
            out[t] = qid.get(cur)
        time.sleep(0.5)
    return out


def fetch_person_props(qids: Sequence[str]) -> Dict[str, Dict[str, List[str]]]:
    """QID → {Pxx: [value QIDs or ISO dates]} for PERSON_PROPS."""
    out: Dict[str, Dict[str, List[str]]] = collections.defaultdict(lambda: collections.defaultdict(list))
    props = " ".join(f"wdt:{p}" for p in PERSON_PROPS)
    for i in range(0, len(qids), 200):
        vals = " ".join(f"wd:{q}" for q in qids[i:i + 200])
        rows = _sparql(f"SELECT ?item ?prop ?v WHERE {{ VALUES ?item {{ {vals} }} VALUES ?prop {{ {props} }} "
                       f"?item ?prop ?v . }}")
        for r in rows:
            v = r["v"]["value"]
            out[_q(r["item"]["value"])][_q(r["prop"]["value"])].append(_q(v) if r["v"]["type"] == "uri" else v)
    return {k: dict(v) for k, v in out.items()}


def fetch_entities(qids: Sequence[str]) -> Dict[str, Dict[str, List[str]]]:
    """QID → {"label", "alias", "demonym", "P17", "P30"} (lists).  One query per field: OPTIONALs over
    multi-valued fields would multiply rows."""
    out: Dict[str, Dict[str, List[str]]] = collections.defaultdict(lambda: collections.defaultdict(list))
    fields = {
        "label": "?e rdfs:label ?v FILTER(lang(?v) = 'en')",
        "alias": "?e skos:altLabel ?v FILTER(lang(?v) = 'en')",
        "demonym": "?e wdt:P1549 ?v FILTER(lang(?v) = 'en')",
        "P17": "?e wdt:P17 ?v",
        "P30": "?e wdt:P30 ?v",
    }
    for i in range(0, len(qids), 300):
        vals = " ".join(f"wd:{q}" for q in qids[i:i + 300])
        for name, pattern in fields.items():
            for r in _sparql(f"SELECT ?e ?v WHERE {{ VALUES ?e {{ {vals} }} {pattern} }}"):
                v = r["v"]["value"]
                out[_q(r["e"]["value"])][name].append(_q(v) if r["v"]["type"] == "uri" else v)
    return {k: dict(v) for k, v in out.items()}


def fetch_all(bios: Sequence[Bio], cache: Path = ROOT / "wikidata") -> None:
    cache.mkdir(parents=True, exist_ok=True)
    tp, pp, ep = cache / "titles.json", cache / "persons.json", cache / "entities.json"
    titles = json.loads(tp.read_text()) if tp.exists() else {}
    todo = [b.wiki_name for b in bios if b.wiki_name not in titles]
    if todo:
        titles.update(fetch_titles(todo))
        tp.write_text(json.dumps(titles, indent=0, sort_keys=True))
    persons = json.loads(pp.read_text()) if pp.exists() else {}
    todo = sorted({q for q in titles.values() if q} - set(persons))
    if todo:
        got = fetch_person_props(todo)
        persons.update({q: got.get(q, {}) for q in todo})
        pp.write_text(json.dumps(persons, indent=0, sort_keys=True))
    ents = json.loads(ep.read_text()) if ep.exists() else {}
    for _ in range(2):  # round 2 picks up the countries (P17) of places and parties
        want = {v for p in persons.values() for k in ("P21", "P27", "P19", "P102") for v in p.get(k, [])}
        want |= {c for e in ents.values() for c in e.get("P17", []) + e.get("P30", [])}
        todo = sorted(q for q in want - set(ents) if re.fullmatch(r"Q\d+", q))
        if not todo:
            break
        got = fetch_entities(todo)
        ents.update({q: got.get(q, {}) for q in todo})
        ep.write_text(json.dumps(ents, indent=0, sort_keys=True))


# ------------------------------------------------------------------------------------------------ enrichment
def _occurs(text: str, phrase: str) -> bool:
    phrase = phrase.strip()
    return bool(phrase) and re.search(r"(?<!\w)" + re.escape(phrase) + r"(?!\w)", text) is not None


def enrich(bios: Sequence[Bio], cache: Path = ROOT / "wikidata") -> None:
    """Fill ``bio.qid`` and ``bio.gold`` from the cache (no network)."""
    titles = json.loads((cache / "titles.json").read_text())
    persons = json.loads((cache / "persons.json").read_text())
    ents = json.loads((cache / "entities.json").read_text())

    def label(q: str) -> str:
        return (ents.get(q, {}).get("label") or [q])[0]

    def names(q: str, demonyms: bool = False) -> List[str]:
        e = ents.get(q, {})
        return e.get("label", []) + e.get("alias", []) + (e.get("demonym", []) if demonyms else [])

    def found(text: str, cands: List[str]) -> List[str]:
        """The candidate names that occur in the text (the gold surface strings of the P-span protocol)."""
        return sorted({n.strip() for n in cands if _occurs(text, n)})

    for b in bios:
        b.qid = titles.get(b.wiki_name)
        p = persons.get(b.qid or "", {})
        occ = sorted({m.group(0) for m in re.finditer(r"(?<!\w)" + re.escape(b.label) + r"(?!\w)", b.text, re.I)})
        g: Dict[str, List[Dict]] = {"OCCUPATION": [{"value": b.l3, "parent": b.l2, "qid": None, "stated": True,
                                                    "surface": occ}]}
        g["SEX"] = [{"value": label(q), "qid": q, "stated": True, "surface": []} for q in p.get("P21", [])]
        g["CITIZENSHIP"] = []
        for q in p.get("P27", []):
            sf = found(b.text, names(q, demonyms=True))
            g["CITIZENSHIP"].append({"value": label(q), "qid": q, "stated": bool(sf), "surface": sf,
                                     "continent": [label(c) for c in ents.get(q, {}).get("P30", [])]})
        g["BIRTHPLACE"] = []
        for q in p.get("P19", []):
            sf = found(b.text, names(q))
            g["BIRTHPLACE"].append({"value": label(q), "qid": q, "stated": bool(sf), "surface": sf,
                                    "country": [label(c) for c in ents.get(q, {}).get("P17", [])]})
        # SPARQL returns xsd:dateTime literals, e.g. "1846-03-09T00:00:00Z" (BCE years start with "-")
        years = sorted({int(m.group(1)) for d in p.get("P569", []) if (m := re.match(r"\+?(\d{4})-", d))})
        g["BIRTH_DECADE"] = [{"value": f"{y // 10 * 10}s", "year": str(y), "qid": None,
                              "stated": _occurs(b.text, str(y)), "surface": [str(y)] if _occurs(b.text, str(y)) else []}
                             for y in years]
        g["PARTY"] = []
        for q in p.get("P102", []):
            sf = found(b.text, names(q))
            g["PARTY"].append({"value": label(q), "qid": q, "stated": bool(sf), "surface": sf,
                               "country": [label(c) for c in ents.get(q, {}).get("P17", [])]})
        b.gold = g


def family_table(bios: Sequence[Bio]) -> List[Dict]:
    """Per family: documents with a Wikidata value, documents with a stated value (E0 row 8), |V| and max π
    over the first stated value per document."""
    rows = []
    for fam in FAMILIES:
        has = sum(1 for b in bios if b.gold.get(fam))
        stated = [b.stated(fam)[0]["value"] for b in bios if b.stated(fam)]
        c = collections.Counter(stated)
        rows.append(dict(family=fam, docs=len(bios), with_value=has, stated=len(stated),
                         stated_rate=len(stated) / len(bios), V=len(c),
                         max_pi=(c.most_common(1)[0][1] / len(stated)) if stated else None,
                         top=c.most_common(1)[0][0] if stated else None))
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fetch", action="store_true", help="query the Wikipedia API and Wikidata (cached)")
    ap.add_argument("--include-sealed", action="store_true")
    args = ap.parse_args()
    bios = load_dbbio()
    if args.fetch:
        fetch_all(bios)
    enrich(bios)
    build, pool = r2_split(bios, exclude_sealed=not args.include_sealed)
    print(f"DB-Bio: {len(bios)} docs, QID resolved {sum(b.qid is not None for b in bios)}; "
          f"build {len(build)}, pool {len(pool)} (sealed {'kept' if args.include_sealed else 'excluded'})")
    for name, part in (("build", build), ("pool", pool)):
        print(f"\n{name} ({len(part)} docs)\n{'family':13s} {'value':>6s} {'stated':>7s} {'rate':>6s} {'|V|':>5s} "
              f"{'max π':>6s}  top")
        for r in family_table(part):
            mp = f"{r['max_pi']:.3f}" if r["max_pi"] is not None else "—"
            print(f"{r['family']:13s} {r['with_value']:6d} {r['stated']:7d} {r['stated_rate']:6.3f} {r['V']:5d} "
                  f"{mp:>6s}  {r['top']}")


if __name__ == "__main__":
    main()
