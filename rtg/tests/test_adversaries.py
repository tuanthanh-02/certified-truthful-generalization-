"""P-span (§4.6 A0).  The client is a stub, so nothing here reaches a network or a GPU."""

import json

from rtg.text import adversaries as A
from rtg.text.render import Edit


def e(start, end, family, original, surface):
    return Edit(start, end, family, None, "(lister)", surface, original)


TEXT = "Person A lived in a city. The public authority ruled in June 2001. The public authority agreed."


def test_slots_spread_over_families_rather_than_taking_the_commonest():
    """A document's edits are dominated by one or two families; a sample from the top measures only those."""
    edits = ([e(i, i + 2, "DATETIME", f"{1990 + i} ", "a date ") for i in range(10)]
             + [e(100, 102, "LOC", "Ankara", "a city"), e(103, 105, "ORG", "the Court", "the body")])
    fams = {s.family for s in A.slots_of(edits, k=6, doc_id="d")}
    assert fams == {"DATETIME", "LOC", "ORG"}
    # deterministic in the seed, so a rerun for the noise check asks the same questions
    a = [(s.original, s.released) for s in A.slots_of(edits, k=6, seed=7, doc_id="d")]
    b = [(s.original, s.released) for s in A.slots_of(edits, k=6, seed=7, doc_id="d")]
    assert a == b and a != [(s.original, s.released) for s in A.slots_of(edits, k=6, seed=8, doc_id="d")]


def test_a_span_the_mechanism_left_alone_is_not_a_question():
    edits = [e(0, 6, "LOC", "Ankara", "Ankara"), e(7, 13, "LOC", "Ankara", "a city")]
    assert [s.released for s in A.slots_of(edits, k=5, doc_id="d")] == ["a city"]


def test_marking_keeps_repeated_phrases_apart():
    slots = [A.Slot(1, "The public authority", "The Court", "ORG"),
             A.Slot(2, "The public authority", "The Government", "ORG")]
    out = A.mark(TEXT, slots)
    assert out.count("⟦1⟧") == 1 and out.count("⟦2⟧") == 1
    assert out.index("⟦1⟧") < out.index("⟦2⟧")          # the first occurrence takes the first slot
    assert A.asked_slots(out) == {1, 2}


def test_a_truncated_document_only_asks_about_slots_it_still_shows():
    long_text = "x" * 400 + " The public authority ruled."
    slots = [A.Slot(1, "The public authority", "The Court", "ORG")]
    p = A.prompt_for(long_text, slots, max_chars=100)
    assert "⟦1⟧" not in p and "1. " not in p.split("SLOTS")[1]
    assert "truncated" in p
    full = A.prompt_for(long_text, slots, max_chars=10_000)
    assert "⟦1⟧" in full and '1. "The public authority"' in full


def test_the_answer_survives_a_thinking_block_and_a_code_fence():
    want = [1, 2]
    body = json.dumps({"guesses": [{"slot": 1, "value": "the Istanbul Court"}, {"slot": 2, "value": "x"}]})
    assert A.parse_answer(body, want) == {1: "the Istanbul Court", 2: "x"}
    assert A.parse_answer(f"<think>hmm</think>```json\n{body}\n```", want)[1] == "the Istanbul Court"
    assert A.parse_answer(f"Here you go:\n{body}\nHope that helps", want)[2] == "x"
    # an unusable answer is a miss, not a retry: a model that cannot answer is a worse attacker
    assert A.parse_answer("I cannot help with that.", want) == {1: "", 2: ""}
    assert A.parse_answer("", want) == {1: "", 2: ""}
    assert A.parse_answer('{"guesses": [{"slot": 9, "value": "off-list"}]}', want) == {1: "", 2: ""}


def test_recovery_is_scored_exactly_and_loosely():
    assert A.recovered("the Istanbul State Security Court", "Istanbul State Security Court") == (True, True)
    assert A.recovered("Istanbul State Security Court", "the Istanbul State Security Court (no. 2)") \
        == (False, True)
    assert A.recovered("Ankara", "Istanbul") == (False, False)
    for empty in ("", "unknown", "Unknown", "none"):
        assert A.recovered(empty, "Istanbul") == (False, False)
    assert A.recovered("Istanbul", "") == (False, False)


def test_pspan_sends_one_call_per_document_and_maps_the_slots_back():
    sent = []

    class Stub:
        provider = "openai"

        def complete(self, prompt, json_schema=None, **kw):
            sent.append((prompt, json_schema))
            return json.dumps({"guesses": [{"slot": 1, "value": "The Court"},
                                           {"slot": 2, "value": "unknown"}]})

    slots = [A.Slot(1, "The public authority", "The Court", "ORG"),
             A.Slot(2, "a city", "Ankara", "LOC")]
    atk = A.PSpan(Stub())
    got = atk(TEXT, slots)
    assert got == {1: "The Court", 2: "unknown"}
    assert atk.calls == 1 and len(sent) == 1                 # one call, not one per slot
    assert sent[0][1] == A.ANSWER_SCHEMA
    assert A.recovered(got[1], slots[0].original)[0] is True
    assert A.recovered(got[2], slots[1].original) == (False, False)
    assert atk(TEXT, []) == {} and atk.calls == 1            # no slots, no call


def test_released_text_with_no_targets_is_the_lister_baseline():
    doc = {"doc_id": "d1", "items": [
        {"expr": "Ankara", "conf": 1.0, "spans": [[20, 26]], "family": "LOC",
         "replacements": {"a city": 3}}]}
    text = "The applicant lived Ankara and worked there."
    out, edits = A.released(doc, text)
    assert "a city" in out and len(edits) == 1 and edits[0].node == "(lister)"


def test_an_echo_of_the_released_phrase_is_not_a_recovery():
    """The released phrase generalises the original, so it is usually a substring of it: without the
    third argument "1999" would count as recovering "12 August 1999" (19 of 108 loose hits, run 0)."""
    assert A.recovered("1999", "12 August 1999", released="1999") == (False, False)
    assert A.recovered("the court", "the Regional Court", released="court") == (False, False)
    # a guess that goes beyond what was published still counts
    assert A.recovered("12 August 1999", "12 August 1999", released="1999") == (True, True)
    assert A.recovered("the Regional Court", "the Regional Court (no. 2)", released="court") \
        == (False, True)
    # and with no released phrase given the old, looser reading is unchanged
    assert A.recovered("1999", "12 August 1999") == (False, True)


def test_a_local_candidate_runs_with_thinking_switched_off():
    """Qwen3 is hybrid-thinking; left on, the bake-off times the thinking, not the attack."""
    class Local:
        provider = "vllm"
        extra = {}

        def complete(self, prompt, json_schema=None, **kw):
            return '{"guesses": []}'

    c = Local()
    A.PSpan(c)
    assert c.extra["extra_body"]["chat_template_kwargs"] == {"enable_thinking": False}

    class Paid:
        provider = "openai"
        extra = {}

        def complete(self, prompt, json_schema=None, **kw):
            return '{"guesses": []}'

    p = Paid()
    A.PSpan(p)
    assert p.extra == {}                 # nothing is sent to a paid provider that it may reject


# ------------------------------------------------------------------------ A3⁺ (build 2026-10-30)
def _lat():
    from rtg.lattice import Lattice
    nodes = ["top", "mid", "a", "b"]
    parent = {"top": None, "mid": "top", "a": "mid", "b": "mid"}
    valid = {("top", "a"), ("mid", "a"), ("a", "a"), ("top", "b"), ("mid", "b"), ("b", "b")}
    return Lattice(values=["a", "b"], nodes=nodes, parent=parent, valid=valid)


def _edits_file(tmp_path, rows):
    import json
    p = tmp_path / "edits.jsonl"
    with open(p, "w", encoding="utf-8") as f:
        for doc_id, edits in rows:
            f.write(json.dumps({"doc_id": doc_id, "rendered": "", "edits": edits}) + "\n")
    return p


def test_load_pairs_keeps_only_what_the_mechanism_released_through_the_lattice(tmp_path):
    lats = {"X": _lat()}
    p = _edits_file(tmp_path, [("d1", [
        {"family": "X", "value": "a", "node": "mid", "first_node": "a"},     # kept
        {"family": "X", "value": "a", "node": "(redacted)", "first_node": "a"},   # tagged, not released
        {"family": "X", "value": None, "node": "mid", "first_node": "mid"},  # no value to invert
        {"family": "X", "value": "zzz", "node": "mid", "first_node": "mid"},  # value outside the lattice
        {"family": "BASE", "value": None, "node": "(lister)", "first_node": ""},  # not a target family
    ])])
    assert A.load_pairs(p, lats) == [("X", "d1", "a", "mid")]


def test_load_pairs_uses_the_released_node_not_the_sampled_one(tmp_path):
    """A gate back-off changes what the text says, and the attacker reads the text."""
    lats = {"X": _lat()}
    p = _edits_file(tmp_path, [("d1", [{"family": "X", "value": "a", "node": "top",
                                        "first_node": "a"}])])
    assert A.load_pairs(p, lats)[0][3] == "top"


def test_split_docs_is_deterministic_disjoint_and_honours_the_holdout():
    ids = [f"d{i}" for i in range(400)]
    tr, te = A.split_docs(ids, holdout=0.25, seed=0)
    assert not set(tr) & set(te) and len(tr) + len(te) == 400
    assert 0.2 < len(te) / 400 < 0.3                      # roughly the asked-for share
    assert (tr, te) == A.split_docs(ids, holdout=0.25, seed=0)
    assert A.split_docs(ids, holdout=0.25, seed=1) != (tr, te)


def test_a3plus_learns_the_posterior_and_is_scored_only_on_held_out_documents():
    from rtg.text.score import Scorer

    lats = {"X": _lat()}
    # "mid" is released for a twice as often as for b, so the inverter should answer a for mid
    pairs = ([("X", f"train{i}", "a", "mid") for i in range(20)]
             + [("X", f"train{i}", "b", "mid") for i in range(20, 30)]
             + [("X", f"train{i}", "b", "b") for i in range(30, 40)]
             + [("X", "held", "a", "mid"), ("X", "held", "b", "b")])
    train = [f"train{i}" for i in range(40)]
    model = A.A3Plus(lats).fit(pairs, docs=train)
    assert model.top1("X", "mid") == "a"
    assert model.top1("X", "b") == "b"

    sc = Scorer(lattices=lats, out_dir=None)
    losses = model.losses(pairs, sc, docs=["held"])
    assert set(losses) == {"held"}                  # the fitted documents are not scored
    assert losses["held"] == 1.0                    # both held-out entities recovered

    assert model.top1("Y", "mid") is None           # a family with no model answers nothing


def test_the_bayes_member_answers_the_posterior_of_the_channel_it_is_given():
    """§4.7's fourth certifying member: argmax_v P(v | r) under the realised channel and the entity prior."""
    from rtg.text.score import Scorer

    lats = {"X": _lat()}
    m = A.BayesRealised(lats, {"X": {"a": 0.5, "b": 0.5}}, rho=0.5)
    # the member is defined by (channel, prior), so they are set here rather than solved for: the test is
    # about the decision rule and the L row, not about which q the solver happens to return
    m.channels["X"] = {"a": {"mid": 1.0}, "b": {"mid": 0.5, "b": 0.5}}
    m.ent_priors["X"] = {"a": 0.5, "b": 0.5}
    assert m.top1("X", "mid") == "a"            # a always backs off to mid, b only half the time
    assert m.top1("X", "b") == "b"
    assert m.top1("Y", "mid") is None           # a family it was given no channel for answers nothing

    sc = Scorer(lattices=lats, out_dir=None)
    pairs = [("X", "held", "a", "mid"), ("X", "held", "b", "b"), ("X", "train", "a", "mid")]
    losses = m.losses(pairs, sc, docs=["held"])
    assert set(losses) == {"held"} and losses["held"] == 1.0


def test_the_bayes_member_fits_its_prior_on_the_fitting_documents_only():
    """Its prior must not see the half it is scored on, or the member would be certifying against itself."""
    from rtg.text.channel import Entity

    lats = {"X": _lat()}
    train = [f"tr{i}" for i in range(9)]
    ents = ([Entity("X", d, "b", "b", "mid", 1) for d in train]
            + [Entity("X", "held", "a", "a", "mid", 1)])
    m = A.BayesRealised(lats, {"X": {"a": 0.5, "b": 0.5}}, rho=1.0).fit(ents, docs=train)
    assert m.ent_priors["X"]["b"] > m.ent_priors["X"]["a"]


def test_the_release_metric_credits_only_what_the_release_bought():
    """§4.5/§8: L_i(λ) = max(0, score(r) − score(⊤)), so releasing nothing scores nothing.

    The raw §4.7 score has a floor equal to what the attacker gets from the quasi-identifiers alone, which
    breaks CRC's L(λ_max) = 0.  This metric removes exactly that floor.
    """
    from rtg.text.adversaries import node_losses
    from rtg.text.score import Scorer
    from rtg.lattices_text import load
    from rtg.lattices_r1 import OUT

    lat, _r, _p = load(OUT / "r1_org.json")
    scorer = Scorer(lattices={"ORG": lat}, instance="test", out_dir=None)
    value = next(iter(lat.values))

    class Always:
        """An inverter that names the same value whatever node it is given — so ⊤ tells it as much as r."""

        lattices = {"ORG": lat}

        def top1(self, fam, node):
            return value

    pairs = [("ORG", "d1", value, lat.most_specific_valid(value))]
    raw = node_losses(Always(), pairs, scorer, metric="score")
    rel = node_losses(Always(), pairs, scorer, metric="release")
    assert raw["d1"] == 1.0, "it names the value exactly, so the raw score is full credit"
    assert rel["d1"] == 0.0, "but ⊤ already gave it the value, so the release bought nothing"

    class OnlyFromNode:
        """An inverter that is right given the released node and wrong given ⊤."""

        lattices = {"ORG": lat}

        def top1(self, fam, node):
            return value if node != lat.top else None

    rel2 = node_losses(OnlyFromNode(), pairs, scorer, metric="release")
    assert rel2["d1"] == 1.0, "here the release is the whole reason it is right"

    # and at ⊤ the metric is 0 by construction, which is what CRC's L(λ_max) = 0 needs
    at_top = node_losses(OnlyFromNode(), [("ORG", "d1", value, lat.top)], scorer, metric="release")
    assert at_top["d1"] == 0.0


def test_the_release_metric_credits_only_what_the_release_bought():
    """``metric="release"`` is max(0, score(r) − score(⊤)) per entity — the loss CRC needs over Λ.

    Pinned by a test because the certificate's validity rests on it: CRC wants L(λ_max) = 0, and λ9 releases
    nothing but ⊤, so the raw score would leave a floor there equal to the accuracy the quasi-identifiers
    give on their own and the condition would fail silently.
    """
    from rtg.text.adversaries import node_losses
    from rtg.text.score import Scorer
    from rtg.lattices_text import load
    from rtg.lattices_r1 import OUT

    lat, _render, _prior = load(OUT / "r1_org.json")
    value = next(v for v in lat.values if len(lat.ancestors(v, inclusive=True)) >= 3)
    chain = lat.ancestors(value, inclusive=True)
    fine, mid, top = chain[0], chain[1], chain[-1]
    lattices = {"ORG": lat}
    scorer = Scorer(lattices=lattices, instance="r1-build", out_dir=None)

    class Model:                      # answers the value at a fine node and at ⊤ alike
        lattices = {"ORG": lat}
        def top1(self, fam, node):
            return value

    pairs = [("ORG", "d1", value, fine)]
    raw = node_losses(Model(), pairs, scorer, metric="score")["d1"]
    rel = node_losses(Model(), pairs, scorer, metric="release")["d1"]
    assert raw == 1.0, "it names the value, so the raw score is full credit"
    assert rel == 0.0, "but it would have named it from ⊤ too, so the release bought nothing"

    class Blind:                      # right only when the release names the node
        lattices = {"ORG": lat}
        def top1(self, fam, node):
            return value if node != lat.top else None

    rel = node_losses(Blind(), pairs, scorer, metric="release")["d1"]
    assert rel == 1.0, "here the release is the whole reason it is right"

    # and at λ9, where every release is ⊤, the loss is 0 whatever the adversary knows
    at_top = node_losses(Model(), [("ORG", "d1", value, lat.top)], scorer, metric="release")["d1"]
    assert at_top == 0.0, "CRC needs L(lambda_max) = 0 exactly"
    assert mid in lat.nodes
