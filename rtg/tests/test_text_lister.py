"""Tests for rtg/text/lister.py with a mock model (no server, no network)."""

import json
import os
import sys

import pytest

from rtg.data.tab import TAB_FILES, tab_root
from rtg.text import lister_prompts as P
from rtg.text.lister import (FROZEN, NEW_HEADINGS, R2_HEADINGS, RUNS, Spec, check_frozen, confidence,  # noqa: E402
                             list_heading, load_runs, prompt_fingerprint, run_documents, specs)

DOC = "Ms K. was treated for a broken arm on 4 May 2004. She is a member of the Green Party."


def test_sixteen_headings_v6_prompts_unchanged():
    sp = specs()
    assert [s.heading for s in sp][-6:] == list(NEW_HEADINGS)
    assert len(sp) == 16
    v6 = {h: (g, d) for h, g, d in P.category_specs()}
    for s in sp[:10]:
        g, d = v6[s.heading]
        assert s.build(DOC) == P.category_prompt(DOC, s.heading, g, d)


def test_the_frozen_prompts_still_give_the_registered_fingerprint():
    """The lister's answers are cached and its prompts pre-registered by fingerprint, so a change to the frozen
    prompt text must show up here rather than as a quietly different question."""
    frozen = json.loads(FROZEN.read_text())
    assert prompt_fingerprint(specs(None, frozen["variant"])) == frozen["prompt_fp_r1"]
    assert prompt_fingerprint(specs(R2_HEADINGS, frozen["variant"])) == frozen["prompt_fp_r2"]


def test_new_headings_share_the_v6_preamble_and_carry_their_cap():
    sp = {s.heading: s for s in specs()}
    preamble = P._PREAMBLE_V5.format(demo_doc=P.DEMO_DOC_V5, text=DOC)
    for h in NEW_HEADINGS:
        p = sp[h].build(DOC)
        assert p.startswith(preamble)                       # same prefix as the v6 calls → prefix cache
        assert f"At most {NEW_HEADINGS[h][2]} lines." in p and "second example" in p
    assert sp["Date"].max_lines == 60 and sp["Date"].output_cap("x" * 8000) == 1350
    assert [s.heading for s in specs(R2_HEADINGS)] == list(R2_HEADINGS)


def test_list_heading_retries_a_cut_answer_with_sampling():
    calls = []

    def complete(prompt, cap, temperature, seed, prefill):
        calls.append((temperature, seed))
        if len(calls) == 1:
            return "<inventory>\nbroken arm => an injury\nbroken arm => an injury\nbro"      # cut off
        return "<inventory>\nbroken arm => an injury\n</inventory>"

    spec = {s.heading: s for s in specs()}["Health"]
    res = list_heading(complete, DOC, spec, 0.0, None, "<inventory>\n")
    assert res["closed"] and res["retries"] == 1 and res["pairs"] == [["broken arm", "an injury"]]
    assert calls[0] == (0.0, None) and calls[1][0] == 0.7


def test_run_documents_resumes_and_confidence(tmp_path):
    sp = specs(["Health", "Date"])

    def complete(prompt, cap, temperature, seed, prefill):
        if "Category: [Health]" in prompt:
            body = "broken arm => an injury" + ("\narm => a body part" if seed == 0 else "")
        else:
            body = "4 May 2004 => 2004"
        return f"<inventory>\n{body}\n</inventory>"

    docs = [("d1", DOC), ("d2", "Nothing here.")]
    run_documents(docs[:1], sp, complete, tmp_path, runs=[0, 1], workers=2)
    run_documents(docs, sp, complete, tmp_path, runs=[0, 1, 2, 3, 4, 5], workers=2)   # resumes d1 for runs 0, 1
    runs = load_runs(tmp_path)
    assert sorted(runs) == [0, 1, 2, 3, 4, 5] and all(len(r) == 2 for r in runs.values())
    assert sum(1 for l in (tmp_path / "run0.jsonl").read_text().splitlines() if '"d1"' in l) == 1
    conf = confidence(runs, "d1")
    assert conf[("Health", "broken arm")] == 1.0 and conf[("Date", "4 May 2004")] == 1.0
    assert conf[("Health", "arm")] == pytest.approx(1 / 6)                # only run 1 (seed 0) lists it
    rec = runs[1]["d1"]
    assert rec["temperature"] == 0.7 and rec["seed"] == 0 and RUNS[1] == (1, 0.7, 0)


def test_pool_refuses_without_matching_freeze(tmp_path):
    fp = prompt_fingerprint(specs())
    path = tmp_path / "frozen.json"
    check_frozen("r1-build", fp, path)                                      # build never needs a freeze
    with pytest.raises(SystemExit):
        check_frozen("r1-pool", fp, path)
    path.write_text(json.dumps({"prompt_fp_r1": "something-else"}))
    with pytest.raises(SystemExit):
        check_frozen("r1-pool", fp, path)
    path.write_text(json.dumps({"prompt_fp_r1": fp}))
    check_frozen("r1-pool", fp, path)
    assert FROZEN.name == "lister_frozen.json"


def test_variants_change_only_the_art9_headings():
    from rtg.text.lister import ART9
    base = {s.heading: s.fingerprint() for s in specs(None, "v1")}
    for v in ("v2", "v3"):
        fps = {s.heading: s.fingerprint() for s in specs(None, v)}
        assert {h for h in fps if fps[h] != base[h]} == set(ART9)
    v2 = {s.heading: s for s in specs(None, "v2")}
    assert "the correct answer is <inventory></inventory>" in v2["Health"].build(DOC)
    assert v2["Health"].screen is None and {s.heading: s for s in specs(None, "v3")}["Health"].screen is not None
    with pytest.raises(ValueError):
        specs(None, "v9")


def test_screening_no_skips_the_listing_call_and_unlocated_is_recorded():
    calls = []

    def complete(prompt, cap, temperature, seed, prefill):
        calls.append(cap)
        if cap == 4:                                       # the screening call
            return "No" if "broken" not in prompt else "Yes."
        return "<inventory>\nbroken arm => an injury\nhomosexual => of a certain orientation\n</inventory>"

    spec = {s.heading: s for s in specs(None, "v3")}["Health"]
    res = list_heading(complete, "Nothing here.", spec, 0.0, None, "<inventory>\n")
    assert res["pairs"] == [] and res["screen"] == "No" and calls == [4]
    res = list_heading(complete, DOC, spec, 0.0, None, "<inventory>\n")
    assert res["screen"] == "Yes." and len(res["pairs"]) == 2
    assert res["unlocated"] == ["homosexual"]                # copied from the example, not in DOC


@pytest.mark.skipif(not (tab_root() / TAB_FILES[-1]).exists(), reason="no TAB checkout (experiments/fetch_data.sh)")
def test_tune_set_is_build_only_balanced_and_fixed():
    from rtg.data.tab import load_tab, r1_ids
    from rtg.text.lister import tune_ids
    docs = load_tab()
    build, pool = r1_ids(docs)
    t = tune_ids(docs, build)
    art9 = {"HEALTH", "POLITICS", "ETHNIC", "BELIEF", "SEX"}
    assert len(t) == 60 and set(t) <= set(build) and t == tune_ids(docs, build)
    assert sum(1 for i in t if docs[i].families() & art9) == 30


def test_shards_write_separate_files_and_load_merges_them(tmp_path):
    sp = specs(["Date"])

    def complete(prompt, cap, temperature, seed, prefill):
        return "<inventory>\n4 May 2004 => 2004\n</inventory>"

    docs = [(f"d{i}", DOC) for i in range(5)]
    run_documents(docs[0::2], sp, complete, tmp_path, runs=[0], workers=2, shard=(0, 2))
    run_documents(docs[1::2], sp, complete, tmp_path, runs=[0], workers=2, shard=(1, 2))
    assert sorted(p.name for p in tmp_path.glob("run0*.jsonl")) == ["run0.s0of2.jsonl", "run0.s1of2.jsonl"]
    assert sorted(load_runs(tmp_path)[0]) == [f"d{i}" for i in range(5)]


def test_shard_docs_is_positional_partition():
    from rtg.text.lister import shard_docs
    docs = [(f"d{i}", "x" * (i * 37 % 101 + 1)) for i in range(50)]
    parts = [shard_docs(docs, i, 3) for i in range(3)]
    assert sorted(d for p in parts for d, _ in p) == sorted(d for d, _ in docs)
    assert parts[1] == docs[1::3]                    # the rule the running pool shards use
