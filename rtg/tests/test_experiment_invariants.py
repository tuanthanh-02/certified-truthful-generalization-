"""Invariants of the experiment layer, each one a mistake that was actually made and caught by reading.

Until this file, 47 of the 53 scripts under experiments/ had no test touching them, and every error of
the 2026-11-13 session was in that layer.  These do not test the scripts end to end -- most need a GPU,
money or twenty minutes -- they pin the properties whose violation produced a clean-looking wrong number:

* a member whose loss at the coarsest point of Lambda is not zero is being credited with the prior
  (the conformal attacker was, by 0.0006, which was its entire signal at lambda 8);
* a member present on one split and missing on the other makes the held-out risk an underestimate;
* an LLM "rewrite" that is a chain of thought was scored as if it were a sentence (21.2% entailment);
* a macro name with a digit in it ends the control sequence early and fails the build somewhere else;
* a bootstrap or a sampler that ignores its seed reports a number nobody can reproduce.

Tests that read run artifacts skip when the artifact is absent, so the suite still runs on a fresh clone.
"""
import json
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "experiments") not in sys.path:
    sys.path.insert(0, str(ROOT / "experiments"))

RENDER = ROOT / "runs" / "rtg" / "render"
SPLITS = ("r1-build", "r1-pool")


def l_matrix(inst):
    p = RENDER / inst / "lambda" / "l_matrix.release.json"
    if not p.exists():
        pytest.skip(f"{p} not built")
    return json.loads(p.read_text(encoding="utf-8"))


# ------------------------------------------------------------------------------------- the L matrix
@pytest.mark.parametrize("inst", SPLITS)
def test_every_member_scores_zero_at_the_coarsest_point(inst):
    """The release metric subtracts the member's own answer at the top of Lambda, so it is 0 there."""
    d = l_matrix(inst)
    assert max(d["points"]) == d["points"][-1]
    for m, rows in d["per_member"].items():
        bad = {doc: v[-1] for doc, v in rows.items() if abs(v[-1]) > 1e-12}
        assert not bad, f"{inst}/{m}: nonzero loss at λ{d['points'][-1]} on {len(bad)} documents"


@pytest.mark.parametrize("inst", SPLITS)
def test_L_is_the_per_document_max_over_the_members(inst):
    d = l_matrix(inst)
    pm = d["per_member"]
    members = [m for m in d["members"] if m != "L"]
    for doc, row in pm["L"].items():
        for i, got in enumerate(row):
            want = max(pm[m][doc][i] for m in members)
            assert got == pytest.approx(want, abs=1e-12), (inst, doc, i)


@pytest.mark.parametrize("inst", SPLITS)
def test_no_document_was_dropped_for_a_missing_member(inst):
    """lambda_mono drops a document that lacks any member's row; that must never happen silently."""
    assert l_matrix(inst)["dropped_incomplete"] == 0


def test_both_splits_carry_the_same_ensemble():
    """A max over fewer members is smaller, so a mismatch makes the held-out risk an underestimate."""
    a, b = (set(l_matrix(i)["members"]) for i in SPLITS)
    assert a == b, f"only on build: {sorted(a - b)}; only on pool: {sorted(b - a)}"


def test_the_certificate_was_validated_against_the_ensemble_it_was_calibrated_on():
    p = RENDER / "r1-build" / "lambda" / "crc.release.json"
    if not p.exists():
        pytest.skip("certificate not built")
    v = json.loads(p.read_text(encoding="utf-8")).get("validation")
    if not v:
        pytest.skip("certificate has no validation block")
    assert sorted(v["members_here"]) == sorted(v["members_there"])
    for a, r in v["per_alpha"].items():
        assert r["holds"] == (r["risk_held_out"] <= float(a) + 1e-12), a


# --------------------------------------------------------------------------- the conformal attacker
def test_lca_of_a_set_is_its_finest_common_ancestor():
    from conformal_attacker import lca
    from rtg.lattice import Lattice

    parent = {"a": "g1", "b": "g1", "c": "g2", "g1": "top", "g2": "top", "top": None}
    valid = set()
    for v in ("a", "b", "c"):
        n = v
        while n is not None:
            valid.add((n, v))
            n = parent[n]
    lat = Lattice(values=["a", "b", "c"], nodes=list(parent), parent=parent, valid=valid)
    assert lca(lat, ["a"]) == "a"
    assert lca(lat, ["a", "b"]) == "g1"
    assert lca(lat, ["a", "c"]) == "top"
    assert lca(lat, []) == "top"


def test_conformal_coverage_was_met_where_it_was_tested():
    p = ROOT / "runs" / "rtg" / "e1" / "conformal_attacker.json"
    if not p.exists():
        pytest.skip("conformal attacker not run")
    d = json.loads(p.read_text(encoding="utf-8"))
    for r in d["rows"]:
        if r["split"] == d["build"]:          # exchangeable by construction: the guarantee must hold
            assert r["coverage"] >= 1 - d["alpha"] - 0.02, r


# ------------------------------------------------------------------------------ the LLM anonymizer
def test_a_chain_of_thought_is_not_mistaken_for_a_rewrite():
    from llm_anonymizer import clean, looks_like_reasoning

    thought = ("Here's a thinking process:\n\n1.  **Analyze User Input:**\n   - **Task:** Anonymize.\n"
               "   - **Constraint 1:** Change as little as possible.\n\n"
               "On a certain date the authorities issued a building prohibition for the plot.")
    sentence = "On a certain date the authorities issued a building prohibition for the plot."
    assert looks_like_reasoning(thought)
    assert not looks_like_reasoning(sentence)
    assert clean(thought) == sentence
    assert clean(f'"{sentence}"') == sentence
    assert clean("<think>hmm</think>" + sentence) == sentence


def test_surface_recovery_is_case_insensitive_and_needs_content():
    from llm_anonymizer import recovered

    assert recovered("diyarbakir", "Diyarbakir")
    assert recovered("the city of Diyarbakir, Turkey", "Diyarbakir")
    assert not recovered("", "Diyarbakir")
    assert not recovered("Ankara", "Diyarbakir")


# ------------------------------------------------------------------------------------ paper macros
def test_macro_names_are_letters_only():
    """TeX ends a control sequence at the first non-letter: \\RtgTop20 is \\RtgTop followed by '20'."""
    import paper_macros

    assert paper_macros.texname("R2") == "RTwo"
    assert paper_macros.texname("marital-status").isalpha()
    try:
        m, _src = paper_macros.macros()
    except SystemExit:
        pytest.skip("artifacts the macros read are not built")
    assert all(k.isalpha() for k in m), [k for k in m if not k.isalpha()]


def test_every_macro_the_paper_uses_is_defined():
    import re

    import paper_macros

    try:
        m, _src = paper_macros.macros()
    except SystemExit:
        pytest.skip("artifacts the macros read are not built")
    used = set()
    for tex in (ROOT / "paper").rglob("*.tex"):
        if "derived" not in tex.parts:
            used |= set(re.findall(r"\\(Rtg[A-Za-z]+)", tex.read_text(encoding="utf-8")))
    assert not sorted(u for u in used if u not in m)


# ---------------------------------------------------------------------------------------- risk CI
def test_the_bootstrap_honours_its_seed_and_brackets_the_mean():
    from risk_ci import interval

    x = [0.0, 0.1, 0.05, 0.2, 0.0, 0.15, 0.07, 0.03]
    a, b = interval(x, 2000, 7), interval(x, 2000, 7)
    assert a == b                                     # same seed, same interval
    mean, lo, hi, upper = a
    assert lo <= mean <= hi and lo < hi
    assert mean <= upper <= hi
    assert interval(x, 2000, 8) != a                  # and the seed is actually used


def test_the_reported_interval_belongs_to_the_reported_risk():
    ci_p = RENDER / "r1-build" / "lambda" / "risk_ci.json"
    crc_p = RENDER / "r1-build" / "lambda" / "crc.release.json"
    if not (ci_p.exists() and crc_p.exists()):
        pytest.skip("risk_ci or certificate not built")
    ci = json.loads(ci_p.read_text(encoding="utf-8"))["by_alpha"]
    val = json.loads(crc_p.read_text(encoding="utf-8"))["validation"]["per_alpha"]
    for a, c in ci.items():
        assert c["r1-pool"]["risk"] == pytest.approx(val[a]["risk_held_out"], abs=5e-5), a
        assert c["r1-pool"]["lo"] <= c["r1-pool"]["risk"] <= c["r1-pool"]["hi"]


# ------------------------------------------------------------------------------ lattice memoisation
def test_memoised_level_matches_the_recursive_definition():
    """``level`` is memoised and iterative; it must still be the height above the deepest leaf."""
    from rtg.lattice import Lattice

    #        a b   c        level 0
    #         g1   |        g1 = 1
    #           top          top = 2 (deepest chain a->g1->top)
    parent = {"a": "g1", "b": "g1", "c": "top", "g1": "top", "top": None}
    valid = set()
    for v in ("a", "b", "c"):
        n = v
        while n is not None:
            valid.add((n, v))
            n = parent[n]
    lat = Lattice(values=["a", "b", "c"], nodes=list(parent), parent=parent, valid=valid)

    def recursive(node):
        kids = [n for n in lat.nodes if lat.parent.get(n) == node]
        return 0 if not kids else 1 + max(recursive(k) for k in kids)

    for node in lat.nodes:
        assert lat.level(node) == recursive(node), node
    assert lat.level("top") == 2 and lat.level("g1") == 1 and lat.level("a") == 0
    assert sorted(lat.children("top")) == ["c", "g1"]
    assert lat.children("a") == []
    assert lat.default_cost() == {n: float(recursive(n)) for n in lat.nodes}


def test_posterior_cache_is_dropped_on_refit():
    """A refitted inverter must not answer from the model it had before."""
    from rtg.adversary import LearnedInverterAdversary
    from rtg.lattice import Lattice

    parent = {"a": "g", "b": "g", "g": "top", "top": None}
    valid = {(n, v) for v in ("a", "b") for n in (v, "g", "top")}
    lat = Lattice(values=["a", "b"], nodes=list(parent), parent=parent, valid=valid)
    adv = LearnedInverterAdversary(lat).fit([("a", "g")] * 8 + [("b", "g")] * 2)
    first = adv.posterior("g")
    adv.fit([("b", "g")] * 8 + [("a", "g")] * 2)
    assert adv.posterior("g") != first


# -------------------------------------------------------------------------------- the teaser figure
def test_the_teaser_figure_quotes_the_artifacts_it_claims_to():
    """Figure 1 asserts true/false about real strings; a hand-edit or a stale regeneration would
    make the paper's first figure disagree with the run it is read from."""
    import re

    import paper_teaser

    fig = ROOT / "paper" / "derived" / "teaser.tex"
    if not fig.exists():
        pytest.skip("teaser.tex not generated")
    try:
        row, text, ex, sentence_bounds = paper_teaser.load()
    except SystemExit:
        pytest.skip("the artifacts the teaser reads are not built")
    body = fig.read_text(encoding="utf-8")

    hit = [(k, v) for k, v in paper_teaser.sentences(row, text, sentence_bounds).items()
           if text[k[0]:k[1]].strip() == paper_teaser.SENTENCE]
    assert len(hit) == 1, "the sentence Figure 1 is built on is no longer in the render"
    (s0, s1), edits = hit[0]
    rtg = paper_teaser.replay(text[s0:s1], s0, edits, lambda e: e["surface"])
    assert paper_teaser.SENTENCE in body, "Figure 1 does not quote the original sentence"
    assert rtg in body, f"Figure 1's RTG row is not the mechanism's release ({rtg!r})"

    rows = [r for r in ex["by_eps"][paper_teaser.EPS]
            if r["doc"] == paper_teaser.DOC
            and (r["family"], r["original"]) in {(e["family"], e["original"]) for e in edits}
            and paper_teaser.SENTENCE in " ".join(r["premise"].split())]
    assert rows, "no DP draw recorded for the sentence Figure 1 uses"
    # The tick the figure prints for token-level DP must be the one the gate supports.  Read the
    # mark itself, not the row it sits under: an earlier version counted ticks in the sentence line,
    # which holds none, so it agreed with the artifact by accident whatever the figure said.
    head = r"\textit{token-level DP} &"
    assert head in body, "Figure 1 has no token-level DP row"
    block = body.split(head, 1)[1].split(r"\textbf{RTG}", 1)[0]
    marks = re.findall(r"\\ding\{(51|55)\}\\,\\textit\{true\}", block)
    assert len(marks) == 1, f"expected one truthfulness mark in the DP row, found {marks}"
    assert (marks[0] == "51") == all(r["entailed"] for r in rows), (
        "Figure 1's truthfulness mark for token-level DP disagrees with the NLI gate")


def test_the_overview_image_is_not_stale():
    """The overview figure is a PNG, so its numbers are pixels, not macros: nothing else would
    notice when a rerun moves one of them.  overview.asserts.json names what the picture claims."""
    import re

    fig = ROOT / "paper" / "figures"
    spec = fig / "overview.asserts.json"
    if not spec.exists():
        pytest.skip("no overview assertion file")
    d = json.loads(spec.read_text(encoding="utf-8"))
    if not any((fig / d["_image"]).with_suffix(s).exists() for s in (".png", ".pdf")):
        pytest.skip("the overview image is not in the tree, so nothing can be stale")
    nums = ROOT / "paper" / "derived" / "numbers.tex"
    if not nums.exists():
        pytest.skip("numbers.tex not generated")
    defined = dict(re.findall(r"\\newcommand\{\\(\w+)\}\{([^}]*)\}",
                              nums.read_text(encoding="utf-8")))
    drift = {k: (v, defined.get(k)) for k, v in d["asserts"].items() if defined.get(k) != v}
    assert not drift, (
        "the overview image prints numbers the runs no longer support "
        f"(macro: in the image -> current): {drift}. Regenerate it from "
        "paper/figures/overview.prompt.md.")


# --------------------------------------------------------- the shared-attacker comparison (attr_attack)
def test_attr_attack_variants_cover_the_whole_split():
    """A smoke run must not leave a truncated variants file behind.

    The first version of experiments/gpu/attr_attack.sh implemented LIMIT by swapping the variants file
    for a 20-line copy and restoring it from an EXIT trap.  serve_model sets its own EXIT trap, which
    replaced that one, so the swap was never undone and the file was left holding 20 of 398 documents --
    from which --score would have reported a number for the whole split.  LIMIT is passed through now.
    """
    p = ROOT / "runs" / "rtg" / "e1" / "attr_attack.r1-pool.variants.jsonl"
    if not p.exists():
        pytest.skip("attr_attack --prepare has not been run")
    lm = RENDER / "r1-pool" / "lambda" / "l_matrix.release.json"
    if not lm.exists():
        pytest.skip("the held-out L matrix is not built")
    want = len(json.loads(lm.read_text(encoding="utf-8"))["per_member"]["L"])
    got = sum(1 for line in p.read_text(encoding="utf-8").splitlines() if line.strip())
    assert got >= 0.95 * want, (
        f"{p.name} holds {got} documents but the held-out split has {want}; rerun "
        f"`python experiments/attr_attack.py --prepare`")
    for stray in (p.with_suffix(".jsonl.full"), p.with_suffix(".jsonl.smoke")):
        assert not stray.exists(), f"{stray.name} is left over from a smoke run that swapped files"


def test_both_attackers_read_the_same_documents():
    """The two attackers are quoted side by side, so they must have read the same split.

    Section 7 reports the open-weight attacker's losses and the commercial one's in consecutive
    sentences and concludes from the difference that the ranking of the baselines is attacker-dependent.
    That conclusion is only available if the two saw the same documents.  When the split was widened
    from 398 to 780 on 2026-12-03 the paid attacker was re-run the same day and the open-weight one
    could not be -- it needs a GPU host -- so for a while the paper would have put a 398-document row
    beside a 780-document one and called the difference an attacker effect.

    This test is the reason that cannot ship.  It stays red until the second run lands, which is the
    intended signal, and clears itself when it does.
    """
    e1 = ROOT / "runs" / "rtg" / "e1"
    one = e1 / "attr_attack.r1-pool.json"
    two = e1 / "attr_attack.r1-pool.gpt-4o-mini-2024-07-18.json"
    if not (one.exists() and two.exists()):
        pytest.skip("only one attacker has been scored")
    a = json.loads(one.read_text(encoding="utf-8"))
    b = json.loads(two.read_text(encoding="utf-8"))
    assert a["documents"] == b["documents"], (
        f"{a['model']} scored {a['documents']} documents and {b['model']} scored {b['documents']}; "
        f"rerun the smaller one before regenerating paper/derived/numbers.tex, or the paper will "
        f"compare two attackers across two different splits")
    assert a["lam"] == b["lam"], f"the attackers read different release levels: {a['lam']} vs {b['lam']}"


def test_attr_attack_variants_differ_and_share_their_unprotected_text():
    """Every variant must start from the same document and differ only where a protected span was."""
    import re

    p = ROOT / "runs" / "rtg" / "e1" / "attr_attack.r1-pool.variants.jsonl"
    if not p.exists():
        pytest.skip("attr_attack --prepare has not been run")
    from attr_attack import VARIANTS

    rows = [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()][:40]
    assert rows, "no variants written"
    # The expected set comes from VARIANTS, not from a literal: this assertion listed five names while
    # attr_attack scored six, so adding the INTACT-style baseline turned a fairness test into a
    # bookkeeping failure.  A variant attr_attack does not know about is the thing worth failing on.
    written = {v for r in rows for v in r["texts"]}
    assert written <= set(VARIANTS), f"variants nothing scores: {sorted(written - set(VARIANTS))}"
    for r in rows:
        assert set(r["texts"]) == written, r["doc_id"]       # the same variants in every document
        assert r["targets"], f"{r['doc_id']} has no protected target"
    others = sorted(written - {"top"})
    assert others, "nothing to compare with the all-root document"
    # the all-root variant must be the least specific: it may not equal every other one
    same = sum(r["texts"]["top"] == r["texts"][v] for r in rows for v in others)
    assert same < len(others) * len(rows) / 2, \
        "the variants are barely distinguishable from the all-root document"
    # case numbers and other unprotected text survive in every variant, so no variant leaks through them
    for r in rows:
        nums = set(re.findall(r"\bnos?\.\s*\d+", r["texts"]["top"]))
        for v in others:
            if v == "llm":
                continue        # the anonymizer rewrites whole sentences, so positions are not kept
            assert nums <= set(re.findall(r"\bnos?\.\s*\d+", r["texts"][v])) or not nums, \
                f"{r['doc_id']}: {v} dropped a case number the others keep"


def test_a_bare_year_is_not_mistaken_for_a_list_marker():
    """attr_attack's first guess parser stripped "-*0123456789.) " from the left of every line, so the
    attacker's "1995" became "" and scored 0.  It discarded 125 DATETIME guesses against RTG and 40
    against DP, in RTG's favour, on the largest family of the corpus."""
    from attr_attack import unbullet

    for bare in ("1995", "1990s", "12 March 1999", "2004-05"):
        assert unbullet(bare) == bare, bare
    assert unbullet("- Turkey") == "Turkey"
    assert unbullet("1. Ankara") == "Ankara"
    assert unbullet("2) 1990s") == "1990s"
    assert unbullet('  "Istanbul" ') == "Istanbul"
    assert unbullet("") == ""


def test_the_two_attackers_do_not_share_a_store():
    """request_key hashes the request body, and the body is identical whichever model answers it.  One
    store for two attackers would serve a GPT answer to a Gemma lookup and report it as Gemma's."""
    import attr_attack as A

    local = A.paths("r1-pool", A.DEFAULT_ATTACKER)
    paid = A.paths("r1-pool", "gpt-4o-mini-2024-07-18")
    assert local["store"] != paid["store"]
    assert local["json"] != paid["json"] and local["md"] != paid["md"]
    assert local["variants"] == paid["variants"], "both attackers must read the same documents"
    for d in (local["store"], paid["store"]):
        if not d.exists():
            continue
        models = {json.loads(l).get("model", "") for l in (d / "answers.jsonl").read_text(
            encoding="utf-8").splitlines() if l.strip()}
        assert len(models) == 1, f"{d.name} holds answers from more than one model: {sorted(models)}"


def test_the_anonymizer_version_hides_unprotected_detail_like_the_others():
    """Fairness rule 1 must hold inside the anonymizer's rewritten sentences too.

    The first build rendered non-protected spans (parties, names, case details) generically everywhere
    except inside the sentences the anonymizer rewrote, where it had kept 95% of them verbatim.  Its
    version therefore carried 12,181 details every other version hid, which inflated both what a
    reader learned from it and what an attacker recovered.  A detail the other versions hide must not
    survive verbatim in the anonymizer's version much more often than in RTG's.

    The counting lives in experiments/variant_fairness.py, which writes the artifact the appendix
    quotes; this test reads that artifact rather than recounting a sample of it.
    """
    vf = ROOT / "runs" / "rtg" / "e1" / "variant_fairness.r1-pool.json"
    if not vf.exists():
        pytest.skip("experiments/variant_fairness.py has not been run")
    d = json.loads(vf.read_text(encoding="utf-8"))
    c = d["by_variant"]["roles"]

    # The versions that edit the original text at the span's offsets must equalise *exactly*, and the
    # all-root version is the reference: any difference there is a bug in the substitution itself.
    assert c["top"] == c["rtg"], (
        f"the in-place versions do not hide the same spans: top {c['top']}, rtg {c['rtg']}")
    # The sanitizer draws replacements, and sometimes draws the original value back; that is the
    # mechanism, not a leak, and it has stayed inside a few dozen spans.
    for v in ("dp1", "dp10"):
        assert abs(c[v] - c["rtg"]) <= 60, f"{v} keeps {c[v]} spans against RTG's {c['rtg']}"

    # The two sentence-rewriting baselines cannot be equalised at all (experiments/variant_fairness.py
    # says why), so this bounds the residual instead of forbidding it.  History: before the 2026-11-16
    # fix the anonymizer kept 12x what RTG did.  The threshold below was then set from a 120-document
    # sample that read 1.4x; measured over the whole split on 2026-12-03 the true figure is 1.55x, and
    # it was already 1.58x on the 398 documents scored before the split was widened -- the sample was
    # unrepresentative, nothing regressed.  2.5x leaves room for drift and still catches the 12x state.
    for v in ("llm", "intact"):
        if v not in c:
            continue
        assert c[v] <= 2.5 * c["rtg"], (
            f"{c[v]} hidden details survive verbatim in the {v} version against {c['rtg']} in RTG's")


def test_no_server_can_start_a_silent_download():
    """A repo id missing from the run's HF cache must fail before a card is taken, not download 50 GiB.

    On 2026-11-16 two attack_s.sh runs sat silent for 15 and 25 minutes and then died with nothing in the
    log after "Starting to load model": the model cache is a local disk on each host, gemma-4-26B is in
    host-A's copy of the shared cache and not in host-A's, and vLLM answered that by
    starting a 50 GiB download.  Forcing HF_HUB_OFFLINE only changed the failure (the interrupted download
    left a snapshot missing its larger shard), so the guard is the preflight, and it has to run before the
    server is started rather than beside it.
    """
    sh = (ROOT / "experiments" / "gpu" / "common.sh").read_text(encoding="utf-8")
    assert "check_model()" in sh
    assert "HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1}" not in sh, (
        "offline mode made vLLM fail on a shard that is present; see the note in common.sh")
    body = sh.split("serve_model() {", 1)[1]
    assert 'check_model "$model"' in body, "serve_model must run the weights preflight"
    # and it runs before the server is launched, not after
    assert body.index('check_model "$model"') < body.index("serve_vllm.sh")


# ----------------------------------------------------------------- artifacts older than the render
# Three times on 2026-11-17 a number that had not moved after the render changed turned out to be a
# stale file being read, not a stable result: the pool's l_matrix (lambda_mono had failed and the shell
# pipeline swallowed the failure), the certificate's out-of-sample risk computed from it, and the
# bake-off, which turned out not to read the render at all.
#
# Checking only the files paper_macros.py names as sources is not enough, and that is the lesson of the
# second of those: crc.release.json was freshly written *from* the stale l_matrix, so the paper's source
# looked current while its input was not.  Everything derived under a render directory is checked
# instead, which is blunt but covers the chain.  Two kinds of file are exempt: what the render run
# writes itself, and copies the repo keeps on purpose, which are named <name>.pre-<reason>-<date>.

DERIVED_EXEMPT = ("edits.", "kernel.", "nli_cache", "nli_control_cache", "phrase_cache", "queue.json",
                  "sweep")


def _kept_variant(name):
    """A superseded copy kept on purpose, rather than an artifact that should have been rewritten."""
    return any(m in name for m in (".pre-", ".rev", ".gpu-", ".9point", ".smoke", "9point"))


@pytest.mark.parametrize("instance", ["r1-build", "r1-pool", "r2-build", "r2-pool"])
def test_nothing_derived_from_a_render_predates_it(instance):
    base = ROOT / "runs" / "rtg" / "render" / instance
    if not base.is_dir():
        pytest.skip(f"{instance} has no render directory")
    stale = []
    for d in (base, base / "lambda"):
        edits = list(d.glob("edits.*.jsonl"))
        if not edits:
            continue
        newest = max(e.stat().st_mtime for e in edits)
        for p in list(d.glob("*.json")) + list(d.glob("*.md")):
            if p.name.startswith(DERIVED_EXEMPT) or _kept_variant(p.name):
                continue
            if p.stat().st_mtime < newest - 1.0:
                stale.append(str(p.relative_to(ROOT)))
    assert not stale, (
        f"{instance}: {len(stale)} artifact(s) predate the render they describe, so anything computed "
        f"from them describes a render that no longer exists: {sorted(stale)}. Re-run the script that "
        f"writes each, or rename it <name>.pre-<reason>-<date> if it is kept on purpose.")


def test_a_variant_that_was_not_built_is_not_scored_as_an_empty_one():
    """attr_attack gained a sixth variant (the INTACT-style baseline) that needs a GPU run to exist.

    Until that run happens the file has five, and every loop that walks VARIANTS has to agree on which
    ones are actually present: a loop that assumed all six would read a missing text as empty and score
    it as a perfect defence, which is the most flattering possible error.
    """
    src = (ROOT / "experiments" / "attr_attack.py").read_text(encoding="utf-8")
    assert "intact" in src.split("VARIANTS = ", 1)[1].split("\n", 1)[0]
    # the scoring loops are over the variants every row has, not over the declared tuple
    body = src.split("def score(", 1)[1]
    assert 'present = [v for v in VARIANTS if all(v in r["texts"] for r in rows)]' in body
    assert body.count("for var in present:") >= 3, "a scoring loop still walks VARIANTS unconditionally"


def test_the_intact_baseline_keeps_the_fairness_rule():
    """A span the baseline has no replacement for must fall back to RTG's rendering, not the original.

    This is the rule that was got wrong once already, for the anonymizer: a variant that keeps raw text
    where the others generalize is credited with detail the method never earned, and it inflates both
    what a reader learns from it and what an attacker recovers.
    """
    src = (ROOT / "experiments" / "attr_attack.py").read_text(encoding="utf-8")
    block = src.split('v["intact"]', 1)[1][:300]
    assert 'e["surface"]' in block, "the INTACT variant must fall back to RTG's rendering of the span"


def test_the_generalizer_turns_thinking_off_and_rejects_reasoning():
    """A hybrid-thinking model answers with a <think> block unless told not to.

    On 2026-12-02 the first run of the INTACT-style baseline cached 7,166 spans whose "candidates" were
    the model's reasoning: 69% of them ran over eight words and began "Okay, the user wants me to...".
    Every other caller in this repo disables thinking the same way; this one did not, and the line
    parser accepted whatever came back. Both halves are pinned: the request turns it off, and the
    parser refuses a line that is prose rather than a phrase.
    """
    src = (ROOT / "experiments" / "llm_generalizer.py").read_text(encoding="utf-8")
    assert '"chat_template_kwargs": {"enable_thinking": False}' in src
    assert "extra_body=THINKING_OFF" in src
    assert "<think>" in src, "strip the block too: a server may ignore the flag"
    assert "len(x.split()) <= 8" in src, "the parser must reject a sentence of reasoning"
