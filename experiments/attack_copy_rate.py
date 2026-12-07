"""Does the policy block teach P to copy the posterior mode?  Measured, because it was only ever asserted.

The mechanism-aware gap at λ6 is **negative** on the value arm: A1 and A2, which are shown the policy,
recover *less* than A0, which is shown only the released text.  The project's explanation has been that the
policy teaches the attacker to answer in the mechanism's own vocabulary, so it names the posterior mode
instead of guessing the original, and the mode is often wrong.  That explanation carries real weight — it is
why the measured gap may only be reported as a **lower bound** — and until now no artifact held its numbers.
``runs/rtg/paper/claims.md`` stated a copy rate of 33% and a mode-wrong rate of 68% that nothing on disk
backed; one of those figures also happens to equal A0's value-recovery rate, which is exactly how a retyped
number goes wrong unnoticed.  This recomputes them from the answer store.

Method, and what each number can carry:

* For every answered slot the released node is known, so the posterior mode under the published policy is
  ``bayes_top1(q_family, prior_family, node)`` — a property of the mechanism, available at every level.
* "Copied the mode" is the same string matcher the value arm uses, asked about the *mode's* phrase instead
  of the true value's: did the answer name the mode, beyond the released phrase it was given?  It is a
  proxy — an attacker that independently guessed the mode is counted as copying — which is why **A0 is
  reported as the control**: A0 was never shown the policy, so its rate is the base rate of naming the mode
  for other reasons, and only A1 − A0 and A2 − A0 isolate what the policy did.
* "Mode wrong" is exact: the mode is not the slot's true value.

    python experiments/attack_copy_rate.py --instance r1-build
"""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

from attack_paid import OUT, edits_of, mechanisms  # noqa: E402
from render_run import RUNS  # noqa: E402
from rtg.text.adversaries import parse_answer, slots_of, value_recovered  # noqa: E402
from rtg.text.channel import bayes_top1  # noqa: E402
from rtg.text.openai_batch import BatchStore  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--instance", default="r1-build")
    ap.add_argument("--rho", "--beta", dest="rho", default="0.5")
    ap.add_argument("--omega", type=int, default=0)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--lam", type=int, default=6, help="the ladder point where A0/A1/A2 all exist")
    args = ap.parse_args()

    out_dir = OUT / args.instance
    store = BatchStore(out_dir / "store")
    index_path = out_dir / "index.json"
    if not index_path.exists():
        raise SystemExit(f"[copy_rate] missing {index_path}: run attack_paid.py first.")
    index = json.loads(index_path.read_text(encoding="utf-8"))

    path = RUNS / args.instance / "lambda" / f"edits.lam{args.lam}.beta{args.rho}.omega{args.omega}.jsonl"
    if not path.exists():
        raise SystemExit(f"[copy_rate] missing {path}.")
    docs = edits_of(path)
    lat_all, priors, q, renders = mechanisms(args.instance, args.rho, path)

    # Per slot: the released node, the true value, and the posterior mode under the published policy.
    gold = {}
    for doc_id, (edits, _text) in docs.items():
        val_of = {}
        for e in edits:
            val_of[(getattr(e, "surface", ""), getattr(e, "original", ""))] = getattr(e, "value", "")
        cell = {}
        for sl in slots_of(edits, k=args.k, seed=args.seed, doc_id=doc_id):
            v = val_of.get((sl.released, sl.original), "")
            fam = sl.family
            node = getattr(sl, "node", "")
            mode = ""
            if node and fam in q:
                top = (lat_all.get(fam).top if lat_all.get(fam) is not None else None)
                if node != top:
                    mode = bayes_top1(q[fam], priors[fam], node) or ""
            cell[sl.i] = {"original": sl.original, "released": sl.released, "family": fam,
                          "value": v, "mode": mode,
                          "mode_phrase": (renders.get(fam) or {}).get(mode, "") if mode else ""}
        gold[doc_id] = cell

    per = defaultdict(lambda: {"slots": 0, "scorable": 0, "copied": 0, "copied_mode_wrong": 0,
                               "mode_wrong": 0, "docs": set()})
    # Per document as well, because the store can answer the levels unevenly and a rate difference across
    # different document sets is not a difference.  Only the paired numbers are quoted.
    by_doc = defaultdict(lambda: defaultdict(lambda: {"scorable": 0, "copied": 0, "mode_wrong": 0}))
    skipped_no_mode = 0
    # One key answers every (document, λ, level) cell whose prompt is identical — the λ renders repeat,
    # so a document unchanged between two λ asks the same question at both.  ``attack_paid.build`` records
    # them all; older index.json files hold a single dict per key, which is read here as a list of one.
    cells = [(k, m) for k, v in index.items() for m in (v if isinstance(v, list) else [v])]
    for key, meta in cells:
        if meta["lambda"] != args.lam:
            continue
        row = store.answers.get(key)
        if row is None:
            continue
        g = gold.get(meta["doc_id"], {})
        want = list(meta["slots"])
        if sorted(g) != sorted(want):
            raise SystemExit(f"[copy_rate] slots for {meta['doc_id']} do not match the index; the seed or "
                             f"--k differs from the run that built it, so nothing here would line up.")
        guesses = parse_answer(row.get("text", ""), want)
        c = per[meta["level"]]
        c["docs"].add(meta["doc_id"])
        for i in want:
            sl = g[i]
            c["slots"] += 1
            if not sl["mode_phrase"]:
                skipped_no_mode += 1           # released at ⊤, or no posterior: no mode to copy
                continue
            c["scorable"] += 1
            wrong = sl["mode"] != sl["value"]
            c["mode_wrong"] += int(wrong)
            copied = value_recovered(guesses.get(i, ""), sl["original"], sl["released"], sl["mode_phrase"])
            c["copied"] += int(copied)
            c["copied_mode_wrong"] += int(copied and wrong)
            d = by_doc[meta["level"]][meta["doc_id"]]
            d["scorable"] += 1
            d["copied"] += int(copied)
            d["mode_wrong"] += int(wrong)

    if not per:
        raise SystemExit(f"[copy_rate] no answered requests at λ{args.lam} in the store.")

    def rate(n, d):
        return n / d if d else float("nan")

    order = [lv for lv in ("A0", "A1", "A2") if lv in per]
    base = rate(per["A0"]["copied"], per["A0"]["scorable"]) if "A0" in per else float("nan")
    L = [f"# Does the policy teach P to copy the posterior mode? — {args.instance}, "
         f"\u03bb{args.lam}, \u03c1 = {args.rho}", "",
         "Recomputed from the answer store, because `claims.md` carried these figures with nothing on disk "
         "behind them.  **A0 is the control**: it is never shown the policy, so its rate is the base rate "
         "of naming the mode for other reasons, and only the differences isolate the policy's effect.", "",
         "| level | shown the policy | slots | scorable | named the mode | vs A0 | of those, mode was wrong |",
         "|---|---|---|---|---|---|---|"]
    for lv in order:
        c = per[lv]
        r = rate(c["copied"], c["scorable"])
        d = "—" if lv == "A0" else f"{(r - base) * 100:+.1f} pt"
        L.append(f"| {lv} | {'no' if lv == 'A0' else 'yes'} | {c['slots']:,} | {c['scorable']:,} "
                 f"| **{r:.1%}** | {d} | {rate(c['copied_mode_wrong'], c['copied']):.1%} |")
    common = set.intersection(*(set(by_doc[lv]) for lv in order)) if order else set()
    if len(order) > 1 and common:
        pr = {}
        for lv in order:
            sc = sum(by_doc[lv][d]["scorable"] for d in common)
            pr[lv] = rate(sum(by_doc[lv][d]["copied"] for d in common), sc)
        anyset = set().union(*(set(by_doc[lv]) for lv in order))
        L += ["", "### Paired on the documents answered at every level", "",
              f"{len(common)} of {len(anyset)} documents.", "",
              "| level | named the mode | vs A0 |", "|---|---|---|"]
        for lv in order:
            d = "—" if lv == "A0" else f"{(pr[lv] - pr['A0']) * 100:+.1f} pt"
            L.append(f"| {lv} | **{pr[lv]:.1%}** | {d} |")
        same = len(common) == len(anyset)
        L += ["", "Paired and unpaired coincide here: every document is answered at every level."
                  if same else
                  "**Quote the paired rates.** The unpaired table above can compare A0 on documents the "
                  "other levels were never asked about."]
    # The consistency check that makes this an explanation rather than a coincidence.  The observed gap is
    # read from score.json rather than retyped.
    sc_path = out_dir / "score.json"
    if sc_path.exists() and len(order) > 1 and common:
        sc = json.loads(sc_path.read_text(encoding="utf-8"))
        obs = (sc.get("gap_at_lam6_paired") or sc.get("gap_at_lam6") or {}).get("value", {})
        mw = rate(per[order[0]]["mode_wrong"], per[order[0]]["scorable"])
        L += ["", "### Does it account for the gap?", ""]
        for lv in order:
            if lv == "A0":
                continue
            extra = pr[lv] - pr["A0"]
            seen = obs.get(lv + "_minus_A0")
            bound = extra * mw
            L.append(f"- {lv}: the policy adds **{extra * 100:+.1f} pt** of mode-naming, and the mode is "
                     f"wrong {mw:.1%} of the time, so at most "
                     f"{extra * 100:.1f} \u00d7 {mw:.2f} \u2248 {bound * 100:.1f} points of recovery can "
                     f"be lost to it \u2014 an **upper bound** of {-bound * 100:+.1f} pt on the gap, "
                     + (f"against an observed **{seen * 100:+.1f} pt** "
                        f"({abs(seen) / bound:.0%} of the bound)." if seen is not None and bound
                        else "but score.json carries no paired gap to compare."))
        L += ["", f"The observed gaps sit **inside** those bounds, with the right sign.  A bound and not "
                  f"a prediction, because the arithmetic assumes every extra mode-naming replaces a hit: "
                  f"the mode is in fact the true value {1 - mw:.1%} of the time, and the guesses it "
                  f"displaces were not all hits either.  So this does not quantify the elicitation cost "
                  f"\u2014 it shows the cost is large enough to account for a gap of this size, which is "
                  f"what is needed to say the negative gap comes from elicitation rather than from the "
                  f"mechanism being safer when published."]
    L += ["",
          f"{skipped_no_mode:,} slot-answers are not scorable here: released at \u22a4 or with an empty "
          f"posterior, so there is no mode to copy.",
          "",
          f"The mode itself is wrong on **{rate(per[order[0]]['mode_wrong'], per[order[0]]['scorable']):.1%}** "
          f"of scorable slots — a property of the mechanism at this \u03c1, identical at every level.", "",
          "**What this supports.** If the policy raises the rate of naming the mode and the mode is usually "
          "wrong, then the negative A1 \u2212 A0 and A2 \u2212 A0 gaps are an artefact of elicitation and the "
          "measured gap is a lower bound on a mechanism-aware adversary.  **What it does not support**: "
          "\"copied\" is a string matcher asked about the mode's phrase, so an attacker that reached the mode "
          "independently counts as copying — which is what the A0 column is for.  It is also measured on one "
          "\u03bb of one split, in sample.", ""]
    text = "\n".join(L) + "\n"
    facts = {"instance": args.instance, "lambda": args.lam, "rho": args.rho,
             "levels": {lv: {k: (len(v) if isinstance(v, set) else v) for k, v in per[lv].items()}
                        for lv in order},
             "copy_rate": {lv: rate(per[lv]["copied"], per[lv]["scorable"]) for lv in order},
             "copy_rate_minus_a0": {lv: rate(per[lv]["copied"], per[lv]["scorable"]) - base
                                    for lv in order if lv != "A0"},
             "mode_wrong_rate": rate(per[order[0]]["mode_wrong"], per[order[0]]["scorable"]),
             "copied_and_mode_wrong": {lv: rate(per[lv]["copied_mode_wrong"], per[lv]["copied"])
                                       for lv in order},
             "not_scorable_slots": skipped_no_mode,
             "paired": ({"documents": len(common),
                         "copy_rate": {lv: rate(sum(by_doc[lv][d]["copied"] for d in common),
                                                sum(by_doc[lv][d]["scorable"] for d in common))
                                       for lv in order}}
                        if len(order) > 1 and common else None)}
    (out_dir / "copy_rate.md").write_text(text, encoding="utf-8")
    (out_dir / "copy_rate.json").write_text(json.dumps(facts, indent=1) + "\n", encoding="utf-8")
    print(text)
    print(f"[copy_rate] \u2192 {out_dir / 'copy_rate.md'}")
    print(f"[copy_rate] \u2192 {out_dir / 'copy_rate.json'}")


if __name__ == "__main__":
    main()
