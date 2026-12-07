"""Normalisation on build against gold (docs/experiments.md §4.2, E0 row 4).  CPU only.

Input: runs/rtg/norm/<instance>/normalized.jsonl (python -m rtg.text.normalize --task assemble).
R1 (TAB):
  family    for each gold family of TAB, the gold entities whose mentions overlap a candidate, and among those
            the share where an overlapping candidate got an acceptable family (ETHNIC also accepts NATIONALITY,
            §2.1; DEM accepts NATIONALITY / OCCUPATION / ETHNIC);
  Art. 9    for each Art. 9 family we assign: precision against TAB's label (candidate overlaps a gold mention
            of that family), and the share that overlaps no gold mention at all;
  OOV       share of candidates of each family left without a value;
  review    review_sample.csv: 40 random mapped candidates per family (HEALTH, ORG, OCCUPATION, LOC,
            NATIONALITY), to check by hand (E0 row 4: ≥ .90 correct), and 40 that fit no family (UNFIT, kept
            BASE): the check that REROUTE does not drop real values.
R2 (DB-Bio): agreement with the biography's gold — DBpedia class of OCCUPATION candidates, country of
  CITIZENSHIP and of BIRTHPLACE candidates.

    python experiments/normalize_eval.py --instance r1-build
"""

import argparse
import collections
import csv
import json
import os
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rtg.data.tab import _overlaps  # noqa: E402
from rtg.text.candidates import NORM_ROOT  # noqa: E402
from rtg.text.normalize import snippet  # noqa: E402

ACCEPT = {"HEALTH": {"HEALTH"}, "POLITICS": {"POLITICS"}, "ETHNIC": {"ETHNIC", "NATIONALITY"}, "BELIEF": {"BELIEF"},
          "SEX": {"SEX"}, "LOC": {"LOC"}, "DEM": {"NATIONALITY", "OCCUPATION", "ETHNIC"}, "DATETIME": {"DATETIME"},
          "ORG": {"ORG"}}
DEFAULT_SEED = 20261029
ART9 = ("HEALTH", "POLITICS", "ETHNIC", "BELIEF", "SEX")
# TAB also puts Art. 9 labels on dates and names in such a passage (half of BELIEF is dates). By design (§4.2) a
# date stays DATETIME and a name BASE; those entities are counted in rows of their own.
ON_TYPE = {"DATETIME": ("on a date", {"DATETIME"}), "PERSON": ("on a name", {"BASE"})}
VALUE_MAPPED = ("DATETIME", "LOC", "NATIONALITY", "OCCUPATION", "ORG", "HEALTH")


def title_of(it):
    """What the value says, in words, for the reviewer."""
    from rtg.lattices_text import m49_table
    from rtg.text.taxonomies import ORG_GROUPS, icd10_blocks, isco_groups
    value = it.get("value")
    if not value:
        return ""
    kind, code = value.split(":", 1)
    if kind == "icd":
        if code == "ANY":
            return "a health matter"
        if code.startswith("CH"):
            return next(b["chapter_title"] for b in icd10_blocks() if b["chapter"].split()[-1] == code[2:])
        return next((b["title"] for b in icd10_blocks() if b["id"] == code), code)
    if kind == "isco":
        return "not in work" if code == "NIW" else isco_groups()[0].get(code, code)
    if kind == "country":
        return m49_table().get(code, {}).get("name", code)
    if kind == "place":
        return f"{it.get('name')}, {m49_table().get(it.get('country'), {}).get('name', it.get('country'))}"
    if kind == "orgtype":
        return f"{code} ({next(g for g, ts in ORG_GROUPS.items() if code in ts)})"
    return code


def counts_r1(docs, tab):
    """The counting behind the R1 tables, separated so a second split can be measured the same way.

    ``experiments/pool_shift.py`` reads build and pool through this one function: an out-of-sample reading is
    only worth anything if both sides are counted by the same code, and the figure that goes in the paper is
    the *difference*, which two copies of this loop would quietly make wrong.
    """
    fam_cov = collections.defaultdict(lambda: [0, 0, 0])      # gold entities, overlapped, right family
    art9 = collections.defaultdict(lambda: [0, 0, 0])          # assigned, hit own family, hit no gold
    oov = collections.defaultdict(lambda: [0, 0])
    sample = collections.defaultdict(list)
    unfit = 0
    for d in docs:
        doc = tab[d["doc_id"]]
        items = [(it, [tuple(s) for s in it["spans"]]) for it in d["items"]]
        ctx = lambda it: snippet(doc.text, it["spans"][0], 70)          # noqa: E731
        gold_any = [(m.start, m.end) for e in doc.entities for m in e.mentions]
        for e in doc.entities:
            if e.family not in ACCEPT:
                continue
            key, accept = e.family, ACCEPT[e.family]
            if e.family in ART9 and e.mentions[0].entity_type in ON_TYPE:
                tag, accept = ON_TYPE[e.mentions[0].entity_type]
                key = f"{e.family} {tag}"
            ms = [(m.start, m.end) for m in e.mentions]
            over = [it for it, sp in items if any(_overlaps(a, b) for a in sp for b in ms)]
            c = fam_cov[key]
            c[0] += 1
            c[1] += bool(over)
            c[2] += any(it["family"] in accept for it in over)
        for it, sp in items:
            f = it["family"]
            if f in ART9:
                own = [(m.start, m.end) for e in doc.entities_of(f) for m in e.mentions]
                a = art9[f]
                a[0] += 1
                a[1] += any(_overlaps(x, y) for x in sp for y in own)
                a[2] += not any(_overlaps(x, y) for x in sp for y in gold_any)
            if f in VALUE_MAPPED:
                oov[f][0] += it.get("value") is None
                oov[f][1] += 1
            if it.get("how") == "fits no family":
                unfit += 1
                sample["UNFIT"].append((d["doc_id"], it["expr"], ctx(it), "",
                                        "y = not a place, nationality, occupation or organisation"))
            if f in ("HEALTH", "ORG", "OCCUPATION", "LOC", "NATIONALITY") and it.get("value"):
                sample[f].append((d["doc_id"], it["expr"], ctx(it), it["value"], title_of(it)))
    return fam_cov, art9, oov, sample, unfit


def eval_r1(docs, tab_root, out_dir, seed=None, exclude=None):
    seed = DEFAULT_SEED if seed is None else seed
    from rtg.data.tab import load_tab
    fam_cov, art9, oov, sample, unfit = counts_r1(docs, load_tab(tab_root))
    lines = ["| TAB family | gold entities | overlapped by a candidate | … with an acceptable family |", "|---|---|---|---|"]
    for f, (n, o, r) in sorted(fam_cov.items(), key=lambda x: -x[1][0]):
        lines.append(f"| {f} | {n} | {o / n:.2f} | {r / n:.2f} ({r / o if o else 0:.2f} of overlapped) |")
    lines += ["", "| assigned Art. 9 family | candidates | precision vs TAB label | overlap no gold |", "|---|---|---|---|"]
    for f in ART9:
        n, h, z = art9[f]
        if n:
            lines.append(f"| {f} | {n} | {h / n:.2f} | {z / n:.2f} |")
    lines += ["", "| family | candidates | OOV |", "|---|---|---|"]
    lines += [f"| {f} | {t} | {o / t:.2f} |" for f, (o, t) in sorted(oov.items(), key=lambda x: -x[1][1])]
    lv = collections.Counter("OOV" if not it.get("value") else "a health matter (ANY)" if it["value"] == "icd:ANY"
                             else "chapter" if it["value"].startswith("icd:CH") else "block"
                             for d in docs for it in d["items"] if it["family"] == "HEALTH")
    lines += ["", "HEALTH values by level: " + ", ".join(f"{k} {v}" for k, v in lv.most_common())]
    lines += ["", f"Candidates that fit no family (kept BASE): {unfit}. POLITICS, ETHNIC, BELIEF and SEX have no value "
                  "map yet (hand-drafted lattices, §4.3), so they are not in the OOV table."]
    # A sample drawn again with the same seed is the sample the mapping rules were *fixed* from, so grading it
    # again measures the fix against its own training data (E0 row 2 learnt this the hard way: κ 0.738 was
    # contaminated that way).  --seed draws a new one and --exclude drops every (family, doc, expression)
    # already reviewed, so the second measurement is on pairs the rules have never been shown.
    seen = set()
    if exclude:
        with open(exclude, newline="", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                seen.add((row["family"], row["doc_id"], row["expression"]))
    rng = random.Random(seed)
    name = "review_sample.csv" if seed == DEFAULT_SEED else f"review_sample.seed{seed}.csv"
    kept = {f: [r for r in rows if (f, r[0], r[1]) not in seen] for f, rows in sample.items()}
    with open(out_dir / name, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["family", "doc_id", "expression", "context", "value", "value title", "correct (y/n)"])
        for f, rows in sorted(kept.items()):
            for r in rng.sample(rows, min(40, len(rows))):
                w.writerow([f, *r, ""])
    if exclude:
        lines += ["", f"Review sample `{name}`: drawn with seed {seed}, excluding the {len(seen)} rows of "
                      f"`{Path(exclude).name}`; pool per family after the exclusion: "
                      + ", ".join(f"{f} {len(r)}" for f, r in sorted(kept.items())) + "."]
    return lines


def eval_r2(docs):
    from rtg.data.dbbio import enrich, load_dbbio
    bios = {b.doc_id: b for b in load_dbbio()}
    enrich(list(bios.values()))
    countries = json.loads(Path("data/geo/wikidata_countries.json").read_text())
    from rtg.lattices_text import country_iso, m49_table
    m49 = m49_table()
    ents = json.loads(Path("data/dbbio/wikidata/entities.json").read_text())
    occ = [0, 0]
    cit = [0, 0]
    bp = [0, 0]
    for d in docs:
        b = bios[d["doc_id"]]
        o = collections.Counter(it["value"] for it in d["items"] if it["family"] == "OCCUPATION" and it.get("value"))
        if o:
            occ[1] += 1
            occ[0] += o.most_common(1)[0][0] == b.l3
        gold_c = {country_iso(g["qid"], countries, m49) for g in b.gold.get("CITIZENSHIP", [])}
        got_c = {it["value"][8:] for it in d["items"] if it["family"] == "CITIZENSHIP" and it.get("value")}
        if gold_c - {None} and got_c:
            cit[1] += 1
            cit[0] += bool(gold_c & got_c)
        gold_p = {country_iso(c, countries, m49) for g in b.gold.get("BIRTHPLACE", []) for c in ents.get(g["qid"], {}).get("P17", [])}
        got_p = set()
        for it in d["items"]:
            v = it.get("value") or ""
            if it["family"] == "BIRTHPLACE" and v.startswith("country:"):
                got_p.add(v[8:])
            elif it["family"] == "BIRTHPLACE" and it.get("value"):
                got_p.add(it.get("country"))
        if gold_p - {None} and got_p:
            bp[1] += 1
            bp[0] += bool(gold_p & got_p)
    return ["| R2 check | documents | agreement |", "|---|---|---|",
            f"| most frequent OCCUPATION class = gold DBpedia l3 | {occ[1]} | {occ[0] / max(occ[1], 1):.2f} |",
            f"| a CITIZENSHIP candidate = gold citizenship | {cit[1]} | {cit[0] / max(cit[1], 1):.2f} |",
            f"| a BIRTHPLACE candidate in the gold birthplace's country | {bp[1]} | {bp[0] / max(bp[1], 1):.2f} |"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--instance", required=True)
    ap.add_argument("--tab", default=None, help="TAB checkout (default: $TAB_ROOT, else data/tab)")
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED, help="review-sample draw")
    ap.add_argument("--exclude", default=None,
                    help="a review_sample.csv whose rows must not be drawn again")
    args = ap.parse_args()
    out_dir = NORM_ROOT / args.instance
    docs = [json.loads(l) for l in (out_dir / "normalized.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    fams = collections.Counter(it["family"] for d in docs for it in d["items"])
    lines = [f"# Normalisation — {args.instance} ({len(docs)} documents)", "",
             "Candidates per family: " + ", ".join(f"{f} {n}" for f, n in fams.most_common()), ""]
    lines += (eval_r1(docs, args.tab, out_dir, args.seed, args.exclude)
              if args.instance.startswith("r1-") else eval_r2(docs))
    text = "\n".join(lines) + "\n"
    (out_dir / "normalize_eval.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
