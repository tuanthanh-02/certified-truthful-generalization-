"""Text lattices that need no model (docs/experiments.md §4.3): geography (UN M49), dates, birth decade, R2 sex
and R2 occupation.  HEALTH (ICD-10), ORG and R1 OCCUPATION (ISCO) come from an LLM mapping on a GPU host;
POLITICS and ETHNIC are written by hand from build values.

Every lattice is saved as ``experiments/lattices/<name>.json``: ``Lattice.to_json()`` plus ``render`` (node →
noun phrase; family templates are applied at render time, §4.4), ``prior`` (build frequencies, + ½ smoothing),
``family`` and ``source``.  Values come from build only; a pool value outside the lattice is OOV → ⊤ (§4.3).

Cost by node type, not by height: geography city 0, country 1, sub-region 2, region 3, ⊤ 4; dates day 0,
month 1, year 2, decade 3, ⊤ 4.  A value may itself be an inner node (TAB writes "Turkey" as well as
"Istanbul"; a date may be only a year): it is then that node, not a separate leaf with the same text, since two
nodes rendering to one string would break the posterior analysis.  Releasing such a value as itself costs
its type's level; the extra Σπ(v)·level(v) is the same for every mechanism, so the LP optimum is unchanged.

Geography.  Country = Wikidata item with ISO 3166-1 alpha-3 (P298); a historical state goes to its successor
(P1366, followed until an ISO code is found).  Sub-region = M49 intermediate region when there is one
(Caribbean, South America, Eastern Africa, …), else the M49 sub-region; region = M49 region.  Taiwan and Kosovo
are not in M49 and are placed by hand (Eastern Asia, Southern Europe).

    python -m rtg.lattices_text --fetch    # once: Wikidata country facts (cached)
    python -m rtg.lattices_text            # write experiments/lattices/*.json
"""

from __future__ import annotations
import os

import argparse
import calendar
import collections
import csv
import json
import re
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from .lattice import Lattice

ROOT = Path(__file__).resolve().parents[1]
GEO = ROOT / "data" / "geo"
OUT = ROOT / "experiments" / "lattices"
M49_CSV = GEO / "raw" / "m49_en.csv"
COUNTRY_CACHE = GEO / "wikidata_countries.json"
NOT_IN_M49 = {"TWN": ("030", "Eastern Asia"), "XKX": ("039", "Southern Europe")}   # sub-region by hand
# Current entities without an ISO code on Wikidata that are the same country as an ISO item
SAME_AS = {"Q756617": "DNK", "Q21": "GBR", "Q22": "GBR", "Q25": "GBR", "Q26": "GBR", "Q29520": "CHN"}
# Historical states keep their own node and sit under the M49 sub-region of this modern state (by hand where
# Wikidata gives no successor with an ISO code in M49)
PLACED_AS = {"Q15180": "RUS", "Q36704": "SRB", "Q16957": "DEU", "Q27306": "DEU", "Q43287": "DEU", "Q4948": "ITA",
             "Q174193": "GBR", "Q33946": "CZE", "Q12560": "TUR"}
GEO_LEVEL = {"place": 0, "country": 1, "sub": 2, "region": 3, "top": 4}
DATE_LEVEL = {"day": 0, "month": 1, "year": 2, "decade": 3, "top": 4}


# ---------------------------------------------------------------------------------------------------- shared
def typed_lattice(paths: Dict[str, List[str]], level: Dict[str, int]) -> Lattice:
    """Lattice.from_value_paths with cost = the given level of every node."""
    nodes = {n for v, chain in paths.items() for n in [v] + chain}
    missing = nodes - set(level)
    if missing:
        raise ValueError(f"no level for nodes {sorted(missing)[:5]}")
    return Lattice.from_value_paths(paths, cost={n: float(level[n]) for n in nodes})


def smoothed_prior(counts: Dict[str, int], values: Sequence[str], alpha: float = 0.5) -> Dict[str, float]:
    tot = sum(counts.get(v, 0) for v in values) + alpha * len(values)
    return {v: (counts.get(v, 0) + alpha) / tot for v in values}


def save(name: str, lat: Lattice, render: Dict[str, str], prior: Dict[str, float], family: str, source: str,
         out: Path = OUT) -> Path:
    lat.validate()
    missing = [n for n in lat.nodes if n not in render]
    if missing:
        raise ValueError(f"{name}: no render phrase for {missing[:5]}")
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{name}.json"
    path.write_text(json.dumps({"family": family, "source": source, **lat.to_json(),
                                "render": {n: render[n] for n in lat.nodes}, "prior": prior},
                               ensure_ascii=False, indent=1))
    return path


def load(path: Path) -> Tuple[Lattice, Dict[str, str], Dict[str, float]]:
    d = json.loads(Path(path).read_text())
    return Lattice.from_json(d), d["render"], d["prior"]


# ----------------------------------------------------------------------------------------------- geography
def m49_table(path: Path = M49_CSV) -> Dict[str, Dict[str, str]]:
    """ISO alpha-3 → {name, sub (code), sub_name, region, region_name}."""
    out = {}
    with open(path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if not r["ISO-alpha3 Code"]:
                continue
            sub, sub_name = ((r["Intermediate Region Code"], r["Intermediate Region Name"])
                             if r["Intermediate Region Code"] else (r["Sub-region Code"], r["Sub-region Name"]))
            out[r["ISO-alpha3 Code"]] = dict(name=r["Country or Area"], sub=sub, sub_name=sub_name,
                                             region=r["Region Code"], region_name=r["Region Name"])
    regions = {v["sub"]: (v["region"], v["region_name"]) for v in out.values()}
    for iso, (sub, sub_name) in NOT_IN_M49.items():
        out[iso] = dict(name=iso, sub=sub, sub_name=sub_name, region=regions[sub][0], region_name=regions[sub][1])
    return out


def fetch_countries(extra_qids: Iterable[str] = (), cache: Path = COUNTRY_CACHE) -> Dict[str, Dict]:
    """QID → {iso3, label, alias, demonym, successor} for every item with P298 and for ``extra_qids``
    (historical states and the like), following P1366 for those.  Cached."""
    from .data.dbbio import _q, _sparql

    data = json.loads(cache.read_text()) if cache.exists() else {}
    if not data:
        for r in _sparql("SELECT ?c ?iso WHERE { ?c wdt:P298 ?iso . }"):
            data.setdefault(_q(r["c"]["value"]), {})["iso3"] = r["iso"]["value"]
    todo = sorted(set(extra_qids) - set(data))
    for _ in range(4):                                     # successors of successors
        if not todo:
            break
        for q in todo:
            data.setdefault(q, {})
        for i in range(0, len(todo), 200):
            vals = " ".join(f"wd:{q}" for q in todo[i:i + 200])
            for r in _sparql(f"SELECT ?c ?iso ?next WHERE {{ VALUES ?c {{ {vals} }} "
                             f"OPTIONAL {{ ?c wdt:P298 ?iso }} OPTIONAL {{ ?c wdt:P1366 ?next }} }}"):
                q = _q(r["c"]["value"])
                if "iso" in r:
                    data[q]["iso3"] = r["iso"]["value"]
                if "next" in r:
                    data[q].setdefault("successor", []).append(_q(r["next"]["value"]))
        todo = sorted({s for q in todo for s in data[q].get("successor", [])} - set(data))
    need_names = sorted(q for q in data if "label" not in data[q])
    for i in range(0, len(need_names), 200):
        vals = " ".join(f"wd:{q}" for q in need_names[i:i + 200])
        for field, pat in (("label", "rdfs:label"), ("alias", "skos:altLabel"), ("demonym", "wdt:P1549")):
            for r in _sparql(f"SELECT ?c ?v WHERE {{ VALUES ?c {{ {vals} }} ?c {pat} ?v FILTER(lang(?v) = 'en') }}"):
                data[_q(r["c"]["value"])].setdefault(field, []).append(r["v"]["value"])
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(data, ensure_ascii=False, indent=0, sort_keys=True))
    return data


def country_iso(qid: str, countries: Dict[str, Dict], m49: Dict[str, Dict], depth: int = 6) -> Optional[str]:
    """ISO alpha-3 under which a country item is placed: its own, SAME_AS / PLACED_AS, or that of its first
    successor in M49."""
    c = countries.get(qid, {})
    if c.get("iso3") in m49:
        return c["iso3"]
    if qid in SAME_AS or qid in PLACED_AS:
        return SAME_AS.get(qid) or PLACED_AS[qid]
    if depth == 0:
        return None
    for s in c.get("successor", []):
        iso = country_iso(s, countries, m49, depth - 1)
        if iso:
            return iso
    return None


def country_node(qid: str, countries: Dict[str, Dict], m49: Dict[str, Dict]) -> Optional[Tuple[str, str]]:
    """(node id, placement ISO): "country:ISO" for a modern country, "country:Q…" for a historical state."""
    iso = country_iso(qid, countries, m49)
    if iso is None:
        return None
    own = countries.get(qid, {}).get("iso3") in m49 or qid in SAME_AS
    return (f"country:{iso}" if own else f"country:{qid}"), iso


def geo_chain(iso: str, m49: Dict[str, Dict], top: str) -> List[str]:
    m = m49[iso]
    return [f"sub:{m['sub']}", f"region:{m['region']}", top]


def geo_render(m49: Dict[str, Dict], countries: Dict[str, Dict], top_phrase: str, top: str) -> Dict[str, str]:
    by_iso = {}
    for q, c in countries.items():   # the Wikidata label of the item that carries the ISO code ("Turkey", "France")
        if c.get("iso3") and c.get("label") and c["iso3"] not in by_iso:
            by_iso[c["iso3"]] = c["label"][0]
    out = {top: top_phrase}
    for iso, m in m49.items():
        out[f"country:{iso}"] = by_iso.get(iso, m["name"])
        out[f"sub:{m['sub']}"] = m["sub_name"]
        out[f"region:{m['region']}"] = m["region_name"]
    return out


def citizenship_lattice(bios, countries, m49):
    """R2 CITIZENSHIP from the stated values on build: country → sub-region → region → "a country"."""
    top, paths, counts, render, oov = "top:country", {}, collections.Counter(), {}, 0
    for b in bios:
        st = b.stated("CITIZENSHIP")
        if not st:
            continue
        node = country_node(st[0]["qid"], countries, m49)
        if node is None:
            oov += 1
            continue
        v, iso = node
        paths[v] = geo_chain(iso, m49, top)
        counts[v] += 1
        if v.startswith("country:Q"):
            render[v] = st[0]["value"]
    level = {n: GEO_LEVEL[n.split(":")[0]] for v, c in paths.items() for n in [v] + c}
    lat = typed_lattice(paths, level)
    render.update(geo_render(m49, countries, "a country", top))
    return lat, render, smoothed_prior(counts, lat.values), oov


def birthplace_lattice(bios, countries, m49, entities):
    """R2 BIRTHPLACE from the stated values on build: place → country (P17) → sub-region → region → "a place".
    A birthplace that is itself a country is that country node."""
    top, paths, counts, render, oov = "top:place", {}, collections.Counter(), {}, 0
    for b in bios:
        st = b.stated("BIRTHPLACE")
        if not st:
            continue
        q = st[0]["qid"]
        node = country_node(q, countries, m49) if q in countries else None
        if node:                                                    # the place is a country
            v, chain = node[0], geo_chain(node[1], m49, top)
            if v.startswith("country:Q"):
                render[v] = st[0]["value"]
        else:
            node = next((n for c in entities.get(q, {}).get("P17", []) if (n := country_node(c, countries, m49))), None)
            if node is None:
                oov += 1
                continue
            v, chain = f"place:{q}", [node[0]] + geo_chain(node[1], m49, top)
            render[v] = st[0]["value"]
            if node[0].startswith("country:Q"):
                render[node[0]] = (countries.get(node[0][8:], {}).get("label") or [node[0][8:]])[0]
        paths[v] = chain
        counts[v] += 1
    level = {n: GEO_LEVEL[n.split(":")[0]] for v, c in paths.items() for n in [v] + c}
    lat = typed_lattice(paths, level)
    render.update(geo_render(m49, countries, "a place", top))
    return lat, render, smoothed_prior(counts, lat.values), oov


# ---------------------------------------------------------------------------------------------------- dates
_MONTHS = {m.lower(): i for i, m in enumerate(calendar.month_name) if m}
_MONTHS.update({m.lower(): i for i, m in enumerate(calendar.month_abbr) if m})
_MONTHS["sept"] = 9
_MON = r"(january|february|march|april|may|june|july|august|september|october|november|december|jan|feb|mar|apr|jun|jul|aug|sep|sept|oct|nov|dec)\.?"


def parse_date(s: str) -> Optional[Tuple[str, str]]:
    """A date expression → (type, canonical): ("day", "1999-03-20"), ("month", "1999-03"), ("year", "1999"),
    ("decade", "1990s"); None if it is not one date (ranges, durations, times of day)."""
    t = " ".join(s.strip().lower().replace(",", " ").split())
    t = re.sub(r"^(on|in|of|since|until|by|from|at|the|during)\s+", "", t)
    t = re.sub(r"(\d)(st|nd|rd|th)\b(?: of\b)?", r"\1", t)
    # "summer of 1988", "end of January 1999", "early 2003" → the month or year that contains them
    q = re.fullmatch(r"(?:early|mid|late|the end of|end of|the beginning of|beginning of|the middle of|middle of|"
                     r"(?:the )?(?:spring|summer|autumn|fall|winter)(?: of)?)[ -](.+)", t)
    if q:
        inner = parse_date(q.group(1))
        return inner if inner and inner[0] in ("month", "year") else None
    m = re.fullmatch(rf"(\d{{1,2}}) {_MON} (\d{{4}})", t) or re.fullmatch(rf"{_MON} (\d{{1,2}}) (\d{{4}})", t)
    if m:
        a, b, y = m.groups()
        d, mon = (a, b) if a.isdigit() else (b, a)
        return _day(int(y), _MONTHS[mon.rstrip(".")], int(d))
    m = re.fullmatch(r"(\d{1,2})[./](\d{1,2})[./](\d{4})", t)                  # 20.03.2003 (day first, ECHR style)
    if m:
        return _day(int(m.group(3)), int(m.group(2)), int(m.group(1)))
    m = re.fullmatch(r"(\d{4})-(\d{2})-(\d{2})", t)
    if m:
        return _day(int(m.group(1)), int(m.group(2)), int(m.group(3)))
    m = re.fullmatch(rf"{_MON} (\d{{4}})", t)
    if m:
        return ("month", f"{int(m.group(2)):04d}-{_MONTHS[m.group(1).rstrip('.')]:02d}")
    m = re.fullmatch(r"(\d{4})", t)
    if m and 1000 <= int(t) <= 2100:
        return ("year", t)
    m = re.fullmatch(r"(\d{3})0'?s", t)
    if m:
        return ("decade", f"{m.group(1)}0s")
    return None


def _day(y: int, mon: int, d: int) -> Optional[Tuple[str, str]]:
    if not (1 <= mon <= 12 and 1 <= d <= calendar.monthrange(y, mon)[1]):
        return None
    return ("day", f"{y:04d}-{mon:02d}-{d:02d}")


def date_chain(kind: str, canon: str) -> List[str]:
    y = canon[:4]
    chain = {"day": [f"month:{canon[:7]}", f"year:{y}"], "month": [f"year:{y}"], "year": [], "decade": []}[kind]
    if kind != "decade":
        chain.append(f"decade:{y[:3]}0s")
    return chain + ["top:date"]


# ------------------------------------------------------------------------- entering a lattice above the leaf
# A lattice whose value space was induced from one split does not cover another.  Measured 2026-11-12 on the
# pool: 32.8% of DATETIME items and 35.6% of LOC items carry a value the frozen lattice has never seen — a
# day or a GeoNames place from outside build — while ORG, OCCUPATION and HEALTH, whose lattices come from
# external closed taxonomies (the ORG tree, ISCO-08, ICD-10-CM), are at 0.0%, 0.4% and 17.2%.  Until now such
# an item went straight to ⊤ (``render_document``), which is safe and useless: 42% of the pool's dates and
# 36% of its places would be released as "a date" and "a place".
#
# The repair keeps the lattice exactly as frozen and changes only where the item *enters* it.  An unseen day
# still has a determined chain — day → month → year → decade → ⊤ — and an unseen place has one through the
# country the normaliser already supplies, so the item can enter at the finest ancestor that is a value of
# the lattice and therefore has a solved q row.  Measured: that recovers 99.1% of the pool's unseen dates
# (64.1% at month, 35.0% at year) and 88.4% of its unseen places (at country); the rest still go to ⊤.
#
# What this does and does not certify, which must travel with every figure it touches: the item's true value
# is not in V, so the certificate — max_v P(v | r) <= rho over v in V — bounds the adversary's belief about
# the item's *representation* (the month, the country), not about the finer fact (which day, which town).
# That finer fact is never released, so it is not disclosed; it is simply not modelled.  An entity entering
# at month is therefore protected more coarsely than a build entity whose own day is a value, and the
# comparison between the splits has to say so rather than report one recall against the other.
def entry_value(family: str, value: Optional[str], item: Dict, values) -> Optional[str]:
    """The finest ancestor of ``value`` that is in ``values``, or None to leave the item at ⊤.

    ``values`` is the container of values the mechanism was solved over (``Target.q``), not the lattice's
    nodes: a node with no q row cannot be drawn from.  Only the two families whose value space was induced
    from the build split have a rule here; for every other family an unknown value is a genuine unknown.
    """
    if not value:
        return None
    if value in values:
        return value
    kind, _, canon = value.partition(":")
    if family == "DATETIME" and kind in ("day", "month", "year"):
        # date_chain's own order, minus ⊤: month → year → decade
        for anc in date_chain(kind, canon)[:-1]:
            if anc in values:
                return anc
        return None
    if family in ("LOC", "NATIONALITY"):
        iso = value[8:] if kind == "country" else (item.get("country") or "")
        node = f"country:{iso}"
        if iso and node != value and node in values:
            return node
    return None


def date_render(node: str) -> str:
    kind, val = node.split(":", 1)
    if kind == "day":
        y, m, d = val.split("-")
        return f"{int(d)} {calendar.month_name[int(m)]} {y}"
    if kind == "month":
        y, m = val.split("-")
        return f"{calendar.month_name[int(m)]} {y}"
    if kind == "year":
        return val
    if kind == "decade":
        return f"the {val}"
    return "a date"


def date_lattice(strings: Iterable[str]):
    """From date expressions (build gold): day → month → year → decade → "a date".  Returns the lattice,
    render, prior and the expressions that are not one date (OOV → ⊤)."""
    paths, counts, oov = {}, collections.Counter(), []
    for s in strings:
        p = parse_date(s)
        if p is None:
            oov.append(s)
            continue
        v = f"{p[0]}:{p[1]}"
        paths[v] = date_chain(*p)
        counts[v] += 1
    level = {n: DATE_LEVEL[n.split(":")[0]] for v, c in paths.items() for n in [v] + c}
    lat = typed_lattice(paths, level)
    return lat, {n: date_render(n) for n in lat.nodes}, smoothed_prior(counts, lat.values), oov


def r1_date_values(instance: str = "r1-build") -> List[str]:
    """The normalised date values of an instance, one per entity (document, value) — CRN's unit."""
    path = ROOT / "runs" / "rtg" / "norm" / instance / "normalized.jsonl"
    seen = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        d = json.loads(line)
        for it in d["items"]:
            v = it.get("value")
            if it.get("family") == "DATETIME" and v and (d["doc_id"], v) not in seen:
                seen.add((d["doc_id"], v))
    return [v for _d, v in sorted(seen)]


def date_lattice_from_values(values: Iterable[str]):
    """The R1 date lattice from normalised values, one per entity: the population the mechanism runs on.

    The first version was built from TAB's gold DATETIME entities, while the mechanism is applied to what the
    lister and normaliser find, and the two differ in shape.  On build the procedural dates every judgment of
    the period repeats were counted 2.4–3.8 times too rarely ("1 November 1998", Protocol No. 11: 17 gold
    entities, 57 documents in the render), so the LP was solved against a flatter prior than the one its
    output is read under and the certified posterior understated what was realised (month:1998-11: 0.280
    certified, 0.679 realised).  The gold lattice also lacked 203 of the 4 436 values the normaliser
    produces, which therefore went to ⊤.  Every other R1 lattice already counts the processed population
    (rtg.lattices_r1.build_items); this makes DATETIME do the same (decided 2026-10-30).
    """
    paths, counts = {}, collections.Counter()
    for v in values:
        kind, canon = v.split(":", 1)
        if kind not in ("day", "month", "year", "decade"):
            continue
        paths[v] = date_chain(kind, canon)
        counts[v] += 1
    level = {n: DATE_LEVEL[n.split(":")[0]] for v, c in paths.items() for n in [v] + c}
    lat = typed_lattice(paths, level)
    return lat, {n: date_render(n) for n in lat.nodes}, smoothed_prior(counts, lat.values)


def birth_decade_lattice(bios):
    """R2 BIRTH_DECADE: decade → century → "a time"."""
    paths, counts = {}, collections.Counter()
    for b in bios:
        st = b.stated("BIRTH_DECADE")
        if st:
            dec = st[0]["value"]                                     # "1950s"
            cent = int(dec[:-1]) // 100 + 1
            paths[dec] = [f"century:{cent}", "top:time"]
            counts[dec] += 1
    level = {n: (0 if n.endswith("s") and ":" not in n else 1 if n.startswith("century") else 2)
             for v, c in paths.items() for n in [v] + c}
    lat = typed_lattice(paths, level)
    def ordinal(n):
        return f"{n}{'th' if 10 <= n % 100 <= 20 else {1: 'st', 2: 'nd', 3: 'rd'}.get(n % 10, 'th')}"
    render = {n: (f"the {n}" if ":" not in n else "a time" if n == "top:time" else
                  f"the {ordinal(int(n.split(':')[1]))} century") for n in lat.nodes}
    return lat, render, smoothed_prior(counts, lat.values)


def sex_lattice(bios):
    counts = collections.Counter(b.stated("SEX")[0]["value"] for b in bios if b.stated("SEX"))
    lat = typed_lattice({v: ["a person"] for v in counts}, {**{v: 0 for v in counts}, "a person": 1})
    return lat, {n: n for n in lat.nodes}, smoothed_prior(counts, lat.values)


def dbpedia_occupation(bios):
    from .data.dbbio import occupation_lattice

    lat = occupation_lattice(bios)
    counts = collections.Counter(b.l3 for b in bios)
    label = {b.l3: b.label for b in bios}
    l2_phrase = {"Athlete": "an athlete", "Artist": "an artist", "Scientist": "a scientist",
                 "Politician": "a politician", "RacingDriver": "a racing driver", "Person": "a person"}
    render = {n: label.get(n) or l2_phrase.get(n) or re.sub(r"(?<!^)(?=[A-Z])", " ", n).lower() for n in lat.nodes}
    return lat, render, smoothed_prior(counts, lat.values)


# ------------------------------------------------------------------------------------------------------ CLI
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fetch", action="store_true", help="query Wikidata for country facts (cached)")
    ap.add_argument("--only", choices=["r1_date"], default=None,
                    help="rebuild one lattice and leave the others untouched")
    args = ap.parse_args()
    if args.only == "r1_date":
        lat, render, prior = date_lattice_from_values(r1_date_values("r1-build"))
        path = save("r1_date", lat, render, prior, "DATETIME",
                    "rule (parse_date) over the r1-build entities the normaliser produced")
        print(f"r1_date: |V|={len(lat.values)} nodes={len(lat.nodes)} max π={max(prior.values()):.4f} → {path}")
        return
    from .data.dbbio import enrich, load_dbbio, r2_split
    from .data.tab import load_tab, r1_ids

    bios = load_dbbio()
    enrich(bios)
    build, _ = r2_split(bios)
    ents = json.loads((ROOT / "data/dbbio/wikidata/entities.json").read_text())
    m49 = m49_table()
    if args.fetch or not COUNTRY_CACHE.exists():
        # citizenship values and the countries of birthplaces; a birthplace that is itself a country with an
        # ISO code is already among the ISO items
        refs = {g["qid"] for b in bios for g in b.gold.get("CITIZENSHIP", [])}
        refs |= {c for b in bios for g in b.gold.get("BIRTHPLACE", []) for c in ents.get(g["qid"], {}).get("P17", [])}
        fetch_countries(sorted(refs))
    countries = json.loads(COUNTRY_CACHE.read_text())

    report = []
    lat, render, prior, oov = citizenship_lattice(build, countries, m49)
    report.append(("r2_citizenship", save("r2_citizenship", lat, render, prior, "CITIZENSHIP", "Wikidata P27 + UN M49"), lat, oov))
    lat, render, prior, oov = birthplace_lattice(build, countries, m49, ents)
    report.append(("r2_birthplace", save("r2_birthplace", lat, render, prior, "BIRTHPLACE", "Wikidata P19, P17 + UN M49"), lat, oov))
    lat, render, prior = birth_decade_lattice(build)
    report.append(("r2_birth_decade", save("r2_birth_decade", lat, render, prior, "BIRTH_DECADE", "Wikidata P569"), lat, 0))
    lat, render, prior = sex_lattice(build)
    report.append(("r2_sex", save("r2_sex", lat, render, prior, "SEX", "Wikidata P21"), lat, 0))
    lat, render, prior = dbpedia_occupation(build)
    report.append(("r2_occupation", save("r2_occupation", lat, render, prior, "OCCUPATION", "DBpedia l3 → l2 (DB-Bio)"), lat, 0))

    # the processed population, not TAB gold: see date_lattice_from_values
    lat, render, prior = date_lattice_from_values(r1_date_values("r1-build"))
    report.append(("r1_date", save("r1_date", lat, render, prior, "DATETIME",
                                   "rule (parse_date) over the r1-build entities the normaliser produced"), lat, 0))

    print(f"{'lattice':18s} {'|V|':>6s} {'nodes':>6s} {'height':>6s} {'max π':>6s} {'OOV':>6s}")
    for name, path, lat, n_oov in report:
        prior = json.loads(path.read_text())["prior"]
        print(f"{name:18s} {len(lat.values):6d} {len(lat.nodes):6d} {lat.height:6d} {max(prior.values()):6.3f} {n_oov:6d}")


if __name__ == "__main__":
    main()
