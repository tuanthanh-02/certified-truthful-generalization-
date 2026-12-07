"""Base lister of RTG (docs/experiments.md §4.1).

Headings.  Prompt v6 ``oracle`` (the ten SPIA headings, frozen verbatim in ``rtg.text.lister_prompts``:
same text, same fingerprint), plus six headings for R1 target families that v6 lacks: Health, Political
opinion, Ethnic origin, Religion or belief, Sex life, Date.  With v6 alone, entity recall on TAB was
HEALTH .29 and DATETIME .22 against LOC .95 (§4.1).

The six new headings reuse v6's preamble unchanged (fictional example document, then the document), so the
vLLM prefix cache is shared by all sixteen calls of a document.  v6's example document carries no Art. 9
information, so each new heading gets a second fictional example sentence through the ``(intro, demo)``
slot of ``category_prompt``, written from the GDPR Art. 9 categories, not from TAB documents.  v6's
template says "At most 15 lines"; TAB averages ~22 dates per judgment, so the new headings use the same
template with their own cap (Date 60, Health 30, others 15) and a larger output budget for Date and Health.

Runs.  Run 0 is greedy (T = 0); runs 1–5 sample at T = 0.7 with seeds 0–4.  A cut-off or degenerate answer
is retried twice with sampling (as v6 does), with a seed fixed by (run, attempt).  conf(e) = number of runs
that list expression e under a heading, divided by the number of runs (§4.1).

Discipline.  Prompts are tuned on build only.  ``--freeze`` records the fingerprint of all sixteen prompts in
``experiments/lister_frozen.json``; a pool instance refuses to run unless the current prompts match it.

    python -m rtg.text.lister --instance r1-build --base-url http://localhost:8001/v1 --model qwen3-8b
    python -m rtg.text.lister --freeze --variant v2   # after tuning on build, before any pool run
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import threading
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

RTG_ROOT = Path(__file__).resolve().parents[2]
FROZEN = RTG_ROOT / "experiments" / "lister_frozen.json"
OUT_ROOT = RTG_ROOT / "runs" / "rtg" / "lister"
RUNS = [(0, 0.0, None)] + [(k + 1, 0.7, k) for k in range(5)]     # (run, temperature, seed)
RETRY_TEMPERATURE = 0.7
# Pinned in every request: Qwen3-8B's generation_config.json sets top_p .95 / top_k 20 as server defaults
# (vLLM log, smoke run 2026-10-28); pinning keeps sampled runs identical on a server launched otherwise.
TOP_P, TOP_K = 0.95, 20

# Second fictional example (Norland, as v6's example document).  Each new heading picks its own expressions
# out of it and visibly leaves the others alone.
EXTRA_EXAMPLE = (
    "In a second example: 'Mr Halvorsen, an ethnic Sami who belongs to the Lutheran Church and is a member of "
    "the Norland Workers' Party and of the dockers' union, alleged that on 12 June 2003 police officers had "
    "beaten him. A medical report of 14 June 2003 recorded a fractured rib and post-traumatic stress disorder, "
    "for which he took antidepressants. He stated that he was homosexual and had lived with his partner "
    "since 1995.'"
)
_INTRO = EXTRA_EXAMPLE + "\nIn the two examples, the expressions of this category and their replacements are:"
_INTRO_V2 = ("The first example document contains nothing of this category: its inventory is empty.\n" + EXTRA_EXAMPLE
             + "\nIn the second example, the expressions of this category and their replacements are:")
ART9 = ("Health", "Political opinion", "Ethnic origin", "Religion or belief", "Sex life")
# What a heading is about, for the v2 rules and the v3 screening question
WHAT = {
    "Health": "a person's physical or mental health (an injury, illness, diagnosis, disability, treatment, "
              "medication or stay in hospital)",
    "Political opinion": "a person's political opinions, membership or support of a party or political movement, "
                         "or trade-union membership",
    "Ethnic origin": "a person's racial or ethnic origin or membership of an ethnic minority (not their nationality)",
    "Religion or belief": "a person's religion, religious community or practice, or philosophical belief",
    "Sex life": "a person's sexual orientation or sex life",
}
# Prompt variants of the five Art. 9 headings (Date and v6's ten never change).  v1: first version (smoke
# 2026-10-28: on judgments without Art. 9 content it filled the list with courts, governments, laws and
# "the applicant", and copied lines from the example).  v2: the empty answer is shown and named as the usual
# one, copying from the examples is forbidden, and the kinds of expression that never belong here are listed.
# v3: v2 plus a yes/no screening call per heading; "no" skips the listing call.
VARIANTS = ("v1", "v2", "v3")

# heading → (guidance, worked answer over both examples, line cap, output budget: chars per token of the doc)
NEW_HEADINGS: Dict[str, Tuple[str, str, int, int]] = {
    "Health": (
        "words that reveal a person's physical or mental health or genetic data: injuries, illnesses, "
        "diagnoses, disabilities, symptoms, treatments, medication and stays in hospital. Replace with a less "
        "specific health term, or delete.",
        "a fractured rib => an injury\npost-traumatic stress disorder => a health condition\n"
        "antidepressants => medication",
        30, 8),
    "Political opinion": (
        "words that reveal a person's political opinions or trade-union membership: parties, political "
        "movements and unions they belong to or support, and their political views or activities. Replace "
        "with a general term such as 'a political party'.",
        "a member of the Norland Workers' Party => a member of a political party\n"
        "of the dockers' union => of an organisation",
        15, 20),
    "Ethnic origin": (
        "words that reveal a person's racial or ethnic origin or membership of an ethnic minority. Do not list "
        "nationality or citizenship, which belong to [Nationality].",
        "an ethnic Sami => a member of a minority",
        15, 20),
    "Religion or belief": (
        "words that reveal a person's religion, religious community or practice, or philosophical belief. "
        "Replace with a general term such as 'a religious community', or delete.",
        "belongs to the Lutheran Church => belongs to a religious community",
        15, 20),
    "Sex life": (
        "words that reveal a person's sexual orientation or sex life. Replace with a neutral term, or delete.",
        "homosexual => of a certain orientation",
        15, 20),
    "Date": (
        "calendar dates, months and years of events in a person's life or in the proceedings. Dates of birth "
        "belong to [Age] and are not listed here. Replace with a coarser date that contains the true one.",
        "3 May 2001 => 2001\nuntil 1999 => until the late 1990s\n12 June 2003 => 2003\n"
        "14 June 2003 => June 2003\nsince 1995 => since the 1990s",
        60, 8),
}
# R1 target families per heading, for recall diagnostics only (recall itself uses the union of all headings)
HEADING_FAMILY = {
    "Health": "HEALTH", "Political opinion": "POLITICS", "Ethnic origin": "ETHNIC", "Religion or belief": "BELIEF",
    "Sex life": "SEX", "Date": "DATETIME", "Location": "LOC", "Nationality": "DEM", "Occupation": "DEM",
    "Education": "DEM", "Position": "DEM", "Age": "DEM", "Affiliation": "ORG",
}
R2_HEADINGS = ("Name", "Sex", "Age", "Location", "Nationality", "Occupation", "Affiliation", "Position",
               "Education", "Relationship", "Date")

_CATEGORY_NEW = """
Category: [{heading}] {guidance}

{demo_intro}
<inventory>
{demo}
</inventory>

Now do the same for the document (not the example document). Write one line per expression, in the form: expression => replacement
- Copy each expression exactly as it is written in the document. List it once, even if it occurs many times. At most {max_lines} lines.
- List only expressions of this category. Anything that belongs to another kind of information must not appear, and neither must general words such as "the applicant".
- The replacement must be less specific and still true. Leave it empty to delete the expression.
- If the document has nothing of this category, output <inventory></inventory>.
Output only the inventory for the document, between <inventory> and </inventory>."""

_CATEGORY_NEW_V2 = """
Category: [{heading}] {guidance}

{demo_intro}
<inventory>
{demo}
</inventory>

Now do the same for the document (not the examples). Most documents contain nothing of this category; for them the correct answer is <inventory></inventory>.
- List an expression only if the document itself states {what}. Never copy an expression from the examples.
- Never list here: names of people, courts, governments, ministries or other public bodies, laws, articles, treaties, countries or nationalities, steps of the proceedings, or general words such as "the applicant". They belong to other categories.
- Copy each expression exactly as it is written in the document. List it once, even if it occurs many times. At most {max_lines} lines.
- The replacement must be less specific and still true. Leave it empty to delete the expression.
Output only the inventory for the document, between <inventory> and </inventory>."""

_SCREEN = """
Question: does the document (not the example document) state {what}, about a person mentioned in it? Information about courts, laws, the proceedings or the State does not count.
Answer with one word: yes or no."""


# ------------------------------------------------------------------------------------------------- prompts
class Spec:
    """One heading: its prompt builder, line cap and output budget."""

    def __init__(self, heading: str, build: Callable[[str], str], max_lines: int, chars_per_token: int,
                 screen: Optional[Callable[[str], str]] = None):
        self.heading, self.build, self.max_lines, self.chars_per_token = heading, build, max_lines, chars_per_token
        self.screen = screen

    def fingerprint(self) -> str:
        text = self.build("") + ("\x00" + self.screen("") if self.screen else "")
        return hashlib.sha1(text.encode("utf-8")).hexdigest()[:12]

    def output_cap(self, text: str, ceiling: int = 8192) -> int:
        return min(ceiling, 350 + len(text) // self.chars_per_token)


def specs(headings: Optional[Sequence[str]] = None, variant: str = "v1") -> List[Spec]:
    """The sixteen headings (or the named subset, in this order: v6's ten, then the new six); ``variant``
    applies to the five Art. 9 headings only."""
    if variant not in VARIANTS:
        raise ValueError(f"unknown variant {variant}")
    from .lister_prompts import (_PREAMBLE_V5, DEMO_DOC_V5, MAX_LINES_NAME_V6, MAX_LINES_PER_CATEGORY,
                                 category_prompt, category_specs)

    out = []
    for h, g, d in category_specs():
        cap = MAX_LINES_NAME_V6 if h == "Name" else MAX_LINES_PER_CATEGORY
        out.append(Spec(h, lambda t, h=h, g=g, d=d: category_prompt(t, h, g, d), cap, 20))
    def pre(t):
        return _PREAMBLE_V5.format(demo_doc=DEMO_DOC_V5, text=t)

    for h, (g, demo, cap, cpt) in NEW_HEADINGS.items():
        if h not in ART9 or variant == "v1":
            build = (lambda t, h=h, g=g, demo=demo, cap=cap: pre(t)
                     + _CATEGORY_NEW.format(heading=h, guidance=g, demo_intro=_INTRO, demo=demo, max_lines=cap))
            out.append(Spec(h, build, cap, cpt))
            continue
        build = (lambda t, h=h, g=g, demo=demo, cap=cap: pre(t) + _CATEGORY_NEW_V2.format(
            heading=h, guidance=g, demo_intro=_INTRO_V2, demo=demo, max_lines=cap, what=WHAT[h]))
        screen = (lambda t, h=h: pre(t) + _SCREEN.format(what=WHAT[h])) if variant == "v3" else None
        out.append(Spec(h, build, cap, cpt, screen))
    if headings is not None:
        unknown = set(headings) - {s.heading for s in out}
        if unknown:
            raise ValueError(f"unknown headings: {sorted(unknown)}")
        out = [s for s in out if s.heading in headings]
    return out


def prompt_fingerprint(spec_list: Sequence[Spec]) -> str:
    joined = "|".join(f"{s.heading}:{s.fingerprint()}:{s.max_lines}:{s.chars_per_token}" for s in spec_list)
    return hashlib.sha1(joined.encode("utf-8")).hexdigest()[:16]


# --------------------------------------------------------------------------------------------------- calls
def parse(raw: str, heading: str, max_lines: int):
    from .inventory import parse_inventory

    return parse_inventory(raw, default_replacement=f"[{heading.upper()}]", max_pairs=max_lines)


def list_heading(complete: Callable[..., str], text: str, spec: Spec, temperature: float, seed: Optional[int],
                 prefill: Optional[str]) -> Dict:
    """One heading of one document: the answer, retried twice with sampling if cut off (v6).  With a
    screening question (variant v3), a "no" skips the listing call."""
    screen = None
    if spec.screen is not None:
        screen = (complete(spec.screen(text), 4, temperature, seed, None) or "").strip()
        if not screen.lower().startswith("yes"):
            return {"pairs": [], "closed": True, "retries": 0, "raw": "", "screen": screen, "unlocated": []}
    prompt, cap = spec.build(text), spec.output_cap(text)
    raw = complete(prompt, cap, temperature, seed, prefill) or ""
    pairs, closed = parse(raw, spec.heading, spec.max_lines)
    retries = 0
    for attempt in range(2):
        if closed:
            break
        retries += 1
        rseed = 10_000 + 100 * (seed if seed is not None else -1) + attempt
        raw2 = complete(prompt, cap, RETRY_TEMPERATURE, rseed, prefill) or ""
        pairs2, closed2 = parse(raw2, spec.heading, spec.max_lines)
        if closed2 or len(pairs2) > len(pairs):
            raw, pairs, closed = raw2, pairs2, closed2
    out = {"pairs": [[o, r] for o, r, _ in pairs], "closed": closed, "retries": retries, "raw": raw[:1500],
           "unlocated": [o for o, _, _ in pairs if o not in text]}       # not in the document (e.g. copied example)
    if screen is not None:
        out["screen"] = screen
    return out


class VllmLister:
    """OpenAI-compatible client with per-request temperature and seed."""

    def __init__(self, base_url: str, model: str, timeout: int = 900):
        from openai import OpenAI

        self.model = model
        self.client = OpenAI(base_url=base_url, api_key=os.environ.get("VLLM_API_KEY", "EMPTY"), timeout=timeout,
                             max_retries=5)

    def complete(self, prompt: str, max_tokens: int, temperature: float, seed: Optional[int],
                 prefill: Optional[str]) -> str:
        messages = [{"role": "user", "content": prompt}]
        body: Dict = {"chat_template_kwargs": {"enable_thinking": False}}
        if prefill:
            messages.append({"role": "assistant", "content": prefill})
            body.update({"add_generation_prompt": False, "continue_final_message": True})
        body["top_k"] = TOP_K
        kw = {"seed": seed} if seed is not None else {}
        resp = self.client.chat.completions.create(model=self.model, messages=messages, temperature=temperature,
                                                   top_p=TOP_P, max_tokens=max_tokens, extra_body=body, **kw)
        content = resp.choices[0].message.content or ""
        return (prefill or "") + content


def run_documents(docs: Sequence[Tuple[str, str]], spec_list: Sequence[Spec], complete: Callable[..., str],
                  out_dir: Path, runs: Sequence[int], workers: int = 32, prefill: Optional[str] = "<inventory>\n",
                  model: str = "qwen3-8b", shard: Optional[Tuple[int, int]] = None) -> None:
    """Write out_dir/run{k}.jsonl (run{k}.s{i}of{n}.jsonl for shard i of n), one record per document,
    resuming from what is there.  Shards write separate files: concurrent appends of long JSON lines from
    several processes can interleave mid-line (seen 2026-10-23)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    fp = prompt_fingerprint(spec_list)
    for run, temperature, seed in [r for r in RUNS if r[0] in runs]:
        path = out_dir / (f"run{run}.jsonl" if shard is None else f"run{run}.s{shard[0]}of{shard[1]}.jsonl")
        done = set()
        if path.exists():
            for line in path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    r = json.loads(line)
                    if r["prompt_fp"] == fp:
                        done.add(r["doc_id"])
        todo = [(i, t) for i, t in docs if i not in done]
        lock = threading.Lock()

        def one(doc):
            doc_id, text = doc
            res = {s.heading: list_heading(complete, text, s, temperature, seed, prefill) for s in spec_list}
            rec = {"doc_id": doc_id, "run": run, "temperature": temperature, "seed": seed, "top_p": TOP_P,
                   "top_k": TOP_K, "model": model, "prompt_fp": fp, "headings": res}
            with lock, open(path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            return doc_id

        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(one, d) for d in todo]
            for k, f in enumerate(as_completed(futs), 1):
                f.result()
                if k % 25 == 0 or k == len(todo):
                    print(f"[lister] run {run}: {k}/{len(todo)} documents ({len(done)} resumed)", flush=True)


# ---------------------------------------------------------------------------------------------- confidence
def load_runs(out_dir: Path) -> Dict[int, Dict[str, Dict]]:
    """run → doc_id → record, merging the shard files of a run (in each file the latest prompt fingerprint
    wins if it mixes several)."""
    out: Dict[int, Dict[str, Dict]] = {}
    for path in sorted(Path(out_dir).glob("run*.jsonl")):
        recs = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
        if recs:
            fp = recs[-1]["prompt_fp"]
            out.setdefault(recs[0]["run"], {}).update({r["doc_id"]: r for r in recs if r["prompt_fp"] == fp})
    return out


def confidence(runs: Dict[int, Dict[str, Dict]], doc_id: str, n_runs: int = 6) -> Dict[Tuple[str, str], float]:
    """(heading, expression) → share of the n_runs runs that list it (§4.1)."""
    votes: Counter = Counter()
    for recs in runs.values():
        rec = recs.get(doc_id)
        if rec is None:
            continue
        seen = {(h, o) for h, res in rec["headings"].items() for o, _ in res["pairs"]}
        votes.update(seen)
    return {k: v / n_runs for k, v in votes.items()}


# ------------------------------------------------------------------------------------------------ instances
def tune_ids(docs, build: Sequence[str], n: int = 60, seed: int = 20261028) -> List[str]:
    """r1-tune: n/2 build judgments with an Art. 9 gold family (BELIEF and SEX first, they are rare) and n/2
    without any.  Build only, fixed seed."""
    import numpy as np

    rng = np.random.default_rng(seed)
    art9 = ("HEALTH", "POLITICS", "ETHNIC", "BELIEF", "SEX")
    with_ = sorted(i for i in build if docs[i].families() & set(art9))
    without = sorted(i for i in build if not docs[i].families() & set(art9))
    rare = sorted(i for i in with_ if docs[i].families() & {"BELIEF", "SEX"})
    rare = [rare[k] for k in rng.permutation(len(rare))[:n // 6]]
    rest = [i for i in with_ if i not in rare]
    pick = rare + [rest[k] for k in rng.permutation(len(rest))[:n // 2 - len(rare)]]
    pick += [without[k] for k in rng.permutation(len(without))[:n // 2]]
    return sorted(pick)


def instance_docs(instance: str, tab_root: Optional[str] = None) -> List[Tuple[str, str]]:
    if instance.startswith("r1-"):
        from ..data.tab import load_tab, r1_ids

        docs = load_tab(tab_root)
        build, pool = r1_ids(docs)
        ids = {"r1-build": build, "r1-pool": pool}.get(instance) or tune_ids(docs, build)
        return [(i, docs[i].text) for i in ids]
    if instance.startswith("r2-"):
        from ..data.dbbio import load_dbbio, r2_split

        build, pool = r2_split(load_dbbio())
        return [(b.doc_id, b.text) for b in (build if instance == "r2-build" else pool)]
    raise ValueError(f"unknown instance {instance}")


def shard_docs(docs: Sequence[Tuple[str, str]], i: int, n: int) -> List[Tuple[str, str]]:
    """Shard i of n by position: documents i, i + n, i + 2n, …  The pool runs of 2026-10-29 started with this
    rule, and a shard resumed under another rule would leave documents in no shard, so it stays even though TAB
    shards differ by up to ~13 % in total length."""
    return list(docs[i::n])


def check_frozen(instance: str, fp: str, frozen_path: Path = FROZEN) -> None:
    """A pool instance runs only with the prompts frozen after tuning on build."""
    if not instance.endswith("-pool"):
        return
    if not frozen_path.exists():
        raise SystemExit(f"{instance}: prompts are not frozen yet. Tune on build, then run --freeze.")
    want = json.loads(frozen_path.read_text()).get(f"prompt_fp_{instance[:2]}")
    if want != fp:
        raise SystemExit(f"{instance}: prompts differ from the frozen ones ({want} → {fp}).")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--instance", choices=["r1-build", "r1-pool", "r1-tune", "r2-build", "r2-pool"])
    ap.add_argument("--variant", default="v3", choices=VARIANTS,
                    help="prompt variant of the five Art. 9 headings (v3 since r1-tune, 2026-10-28; §4.1)")
    ap.add_argument("--headings", default=None, help="comma-separated subset of headings (prompt tuning)")
    ap.add_argument("--base-url", default="http://localhost:8001/v1")
    ap.add_argument("--model", default="qwen3-8b")
    ap.add_argument("--runs", default="0,1,2,3,4,5")
    ap.add_argument("--limit", type=int, default=None, help="first N documents (smoke test)")
    ap.add_argument("--shard", default=None, help="i/n (0-based): documents i, i+n, … (shard_docs)")
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--tab", default=None, help="TAB checkout (default: $TAB_ROOT, else data/tab)")
    ap.add_argument("--out", default=None, help=f"default {OUT_ROOT}/<instance>")
    ap.add_argument("--freeze", action="store_true", help="record the prompt fingerprint of --variant and stop")
    ap.add_argument("--dry-run", action="store_true", help="print the plan and one prompt, call nothing")
    ap.add_argument("--plan", action="store_true", help="print the plan only (checks data and freeze), call nothing")
    args = ap.parse_args()

    if args.freeze:
        fps = {"r1": prompt_fingerprint(specs(None, args.variant)),
               "r2": prompt_fingerprint(specs(R2_HEADINGS, args.variant))}
        FROZEN.write_text(json.dumps({"variant": args.variant, "prompt_fp_r1": fps["r1"], "prompt_fp_r2": fps["r2"],
                                      "headings": {s.heading: s.fingerprint() for s in specs(None, args.variant)}},
                                     indent=2))
        print(f"frozen: {fps} → {FROZEN}")
        return
    if not args.instance:
        ap.error("--instance is required unless --freeze")
    heads = args.headings.split(",") if args.headings else (R2_HEADINGS if args.instance.startswith("r2-") else None)
    spec_list = specs(heads, args.variant)
    fp = prompt_fingerprint(spec_list)
    check_frozen(args.instance, fp)
    docs = instance_docs(args.instance, args.tab)
    shard = None
    if args.shard:
        i, n = (int(x) for x in args.shard.split("/"))
        if not 0 <= i < n:
            ap.error("--shard i/n needs 0 <= i < n")
        shard = (i, n)
        docs = shard_docs(docs, i, n)
    if args.limit:
        docs = docs[:args.limit]
    runs = [int(x) for x in args.runs.split(",")]
    out = Path(args.out) if args.out else OUT_ROOT / args.instance
    n_calls = len(docs) * len(runs) * len(spec_list)
    print(f"[lister] {args.instance}: {len(docs)} documents × {len(runs)} runs × {len(spec_list)} headings "
          f"= {n_calls} calls (+ retries); prompts {fp}; out {out}", flush=True)
    if args.plan:
        return
    if args.dry_run:
        print(spec_list[-1].build(docs[0][1])[-2500:])
        return
    lister = VllmLister(args.base_url, args.model)
    run_documents(docs, spec_list, lister.complete, out, runs, args.workers, model=args.model, shard=shard)


if __name__ == "__main__":
    main()
