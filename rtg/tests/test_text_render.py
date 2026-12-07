"""Tests for rtg/text/render.py (design §4.4): common random numbers, the grammar rules, the family
templates, span choice and the truthful gate.  No model and no GPU: the gate and the phrase fallback are
injected."""

import pytest

from rtg.lattice import Lattice
from rtg.text import render as R


def lat3():
    """leaf → mid → ⊤, costs 0/1/2."""
    return Lattice.from_value_paths({"leaf": ["mid", "top"], "other": ["mid", "top"]},
                                    cost={"leaf": 0.0, "other": 0.0, "mid": 1.0, "top": 2.0})


PHRASES = {"leaf": "a broken arm", "other": "a bruise", "mid": "an injury", "top": "a health matter"}


# ------------------------------------------------------------------------- common random numbers
def test_crn_is_stable_and_in_range():
    u = R.crn_u("001-1", "HEALTH", "leaf", 0)
    assert 0.0 <= u < 1.0 and u == R.crn_u("001-1", "HEALTH", "leaf", 0)
    assert u != R.crn_u("001-1", "HEALTH", "leaf", 1)        # another ω
    assert u != R.crn_u("001-2", "HEALTH", "leaf", 0)        # another document
    assert u != R.crn_u("001-1", "LOC", "leaf", 0)           # another family


def test_node_order_is_by_cost_then_name():
    lat = lat3()
    assert R.node_order(lat, ["top", "mid", "other", "leaf"]) == ["leaf", "other", "mid", "top"]


def test_sample_node_is_inverse_cdf_over_that_order():
    lat = lat3()
    row = {"leaf": 0.25, "mid": 0.25, "top": 0.5}
    assert R.sample_node(lat, row, 0.0) == "leaf"
    assert R.sample_node(lat, row, 0.24) == "leaf"
    assert R.sample_node(lat, row, 0.26) == "mid"
    assert R.sample_node(lat, row, 0.51) == "top"
    assert R.sample_node(lat, row, 0.999999) == "top"
    assert R.sample_node(lat, {}, 0.5) == lat.top            # an empty row falls back to ⊤


def test_the_lambda_lift_raises_a_node_to_a_floor_and_never_lowers_one():
    """§4.5 λ7…λ9: the raise is a floor on how far above the value the released node sits, applied after the
    draw so the same u keeps picking the same node and Λ stays nested (experiments/run_text.py)."""
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "experiments"))
    from run_text import lifter

    lats = {"HEALTH": lat3()}
    chain = lats["HEALTH"].ancestors("leaf")            # ["leaf", "mid", "top"]
    assert chain == ["leaf", "mid", "top"]
    one, two, top = (lifter(lats, l) for l in (1, 2, "top"))
    assert one("HEALTH", "leaf", "leaf") == "mid"        # an identity release is raised one step
    assert one("HEALTH", "leaf", "mid") == "mid"         # already at the floor: left alone, not lowered
    assert one("HEALTH", "leaf", "top") == "top"
    assert two("HEALTH", "leaf", "leaf") == "top"        # two steps up this chain is ⊤
    assert top("HEALTH", "leaf", "leaf") == "top" and top("HEALTH", "leaf", "mid") == "top"
    # a chain shorter than the floor ends at ⊤ rather than running off the end
    assert two("HEALTH", "mid", "mid") == "top"


def test_a_specific_node_keeps_a_small_u_when_the_support_grows():
    """Why the order is canonical: raising ρ adds nodes but must not reshuffle the mapping (§4.4)."""
    lat = lat3()
    tight = {"mid": 0.5, "top": 0.5}
    loose = {"leaf": 0.5, "mid": 0.25, "top": 0.25}
    assert R.node_order(lat, tight) == ["mid", "top"] and R.node_order(lat, loose)[0] == "leaf"
    assert lat.cost[R.sample_node(lat, loose, 0.1)] <= lat.cost[R.sample_node(lat, tight, 0.1)]


# ------------------------------------------------------------------------------- grammar rules
@pytest.mark.parametrize("span,plural", [
    ("bruises", True), ("a bruise", False), ("the State Security Courts", True),
    ("the Convention for the Protection of Human Rights and Fundamental Freedoms", False),
    ("injuries to the wrist and ankles", True), ("the applicant's", False), ("the Court of Appeal", False),
    ("the Kurdish people", True), ("a status", False), ("Diyarbakır", False),
])
def test_looks_plural_uses_the_head_noun(span, plural):
    assert R.looks_plural(span) is plural


@pytest.mark.parametrize("phrase,want", [
    ("an injury to the head", "injuries to the head"), ("a court", "courts"),
    ("a disease of the skin", "diseases of the skin"), ("a contact with health services",
                                                        "contacts with health services"),
    ("a protective services worker", "protective services workers"),
])
def test_pluralise_inflects_the_head(phrase, want):
    assert R.pluralise(phrase) == want


@pytest.mark.parametrize("phrase,span,want", [
    ("a court", "the Vienna Court of Appeal", "the court"),
    ("a court", "a regional court", "a court"),
    ("a court", "the State Security Courts", "the courts"),
    ("an injury to the head", "bruises", "injuries to the head"),
    ("an occupation", "his job", "his occupation"),
    ("a legal, social or cultural professional", "the applicant's lawyer",
     "the legal, social or cultural professional"),
    # a phrase with no indefinite article is a proper or mass noun: left alone
    ("Kurdish", "the Kurds", "Kurdish"),
    ("Turkey", "İstanbul", "Turkey"),
    ("viral hepatitis", "hepatitis C", "viral hepatitis"),
])
def test_fit_follows_the_span_form(phrase, span, want):
    assert R.fit(phrase, span) == want


def test_fit_capitalises_only_at_a_sentence_start_and_only_with_the_text():
    text = "He fell. The court agreed."
    assert R.fit("a court", "The court", text, text.index("The court")) == "The court"
    assert R.fit("a court", "the court", text, text.index("The court")) == "the court"   # span is lower-case
    assert R.fit("a court", "The court") == "the court"      # no text: no way to know, so no capital
    assert R.fit("a court", "court", text, 3) == "a court"


def test_indefinite_article_follows_the_vowel():
    assert R.fit("a injury", "a bruise") == "an injury"
    assert R.fit("an court", "a tribunal") == "a court"


# --------------------------------------------------------------------------- family templates
def test_the_span_decides_which_form_a_nationality_node_takes():
    """Three shapes on build 2026-10-30: a person (448 mentions), the state itself (265), a bare
    adjective (417).  The person form on a state reads "an application against the national of a country
    in Western Europe", which the NLI gate threw out."""
    ren = {"country:TUR": "Turkey", "sub:145": "Western Asia", "top:country": "a country"}
    assert R.phrase_for("NATIONALITY", "country:TUR", ren, "a Turkish national") == "a national of Turkey"
    assert R.phrase_for("NATIONALITY", "sub:145", ren, "two Turkish nationals") == \
        "a national of a country in Western Asia"
    assert R.phrase_for("NATIONALITY", "top:country", ren, "a Turkish citizen") == "a national of some country"
    # the state itself: the node speaks for itself
    for span in ("the Republic of Turkey", "the United Kingdom", "Turkey"):
        assert R.phrase_for("NATIONALITY", "country:TUR", ren, span) == "Turkey"
        assert R.phrase_for("NATIONALITY", "sub:145", ren, span) == "Western Asia"
    assert R.fit(R.phrase_for("NATIONALITY", "sub:145", ren, "two Turkish nationals"),
                 "two Turkish nationals") == "nationals of a country in Western Asia"


def test_an_edit_takes_in_the_head_noun_the_span_left_behind():
    text = "lodged by a Turkish national, Mr X"
    a = text.index("Turkish")
    b = a + len("Turkish")
    assert text[a:R.extend_head(text, a, b)] == "Turkish national"
    assert R.extend_head(text, a, b, ceiling=b) == b         # never across the next edit
    assert R.extend_head("in Turkey, where", 3, 9) == 9      # no head noun to take


def test_ethnic_template_needs_an_origin_marker_in_the_span():
    from rtg.text.art9_values import ETHNIC_TOP, MAJORITY, MINORITY

    eren = {"Kurdish": "Kurdish", MINORITY: MINORITY, MAJORITY: MAJORITY, ETHNIC_TOP: ETHNIC_TOP}
    assert R.phrase_for("ETHNIC", "Kurdish", eren, "of Kurdish origin") == "of Kurdish origin"
    assert R.phrase_for("ETHNIC", MINORITY, eren, "the Kurdish people") == "of a minority ethnic origin"
    assert R.phrase_for("ETHNIC", ETHNIC_TOP, eren, "Roma ethnicity") == "of some ethnic or national origin"
    assert R.phrase_for("ETHNIC", "Kurdish", eren, "Kurdish") == "Kurdish"       # a bare adjective
    # a family with no template keeps the node's own phrase
    assert R.phrase_for("HEALTH", "mid", PHRASES) == "an injury"


# ------------------------------------------------------------------------------ spans and text
def test_sentence_bounds():
    text = "One. Two is here! Three?"
    assert text[slice(*R.sentence_bounds(text, 5, 8))] == " Two is here!"
    assert text[slice(*R.sentence_bounds(text, 0, 3))] == "One."


def test_choose_spans_keeps_the_longest_then_the_most_confident():
    items = [{"expr": "x", "conf": 0.5, "spans": [[10, 20]]},      # longest: wins
             {"expr": "y", "conf": 1.0, "spans": [[12, 16]]},      # inside it: dropped
             {"expr": "z", "conf": 0.2, "spans": [[20, 25]]},      # abuts, no overlap: kept
             {"expr": "w", "conf": 0.9, "spans": [[20, 25]]}]      # same span, more confident: wins
    got = R.choose_spans(items)
    assert [(it["expr"], sp) for it, sp in got] == [("x", (10, 20)), ("w", (20, 25))]


# ---------------------------------------------------------------------------------- rendering
def doc_one(value="leaf"):
    return {"doc_id": "d1", "items": [
        {"expr": "a broken arm", "conf": 1.0, "spans": [[9, 21]], "family": "HEALTH", "value": value},
        {"expr": "Mr X", "conf": 1.0, "spans": [[0, 4]], "family": "BASE", "value": None,
         "replacements": {"Person A": 3}}]}


TEXT = "Mr X had a broken arm after the fall."


def tgt(q):
    return {"HEALTH": R.Target("HEALTH", lat3(), PHRASES, q)}


def test_render_document_targets_and_non_targets():
    log = R.render_document(doc_one(), TEXT, tgt({"leaf": {"mid": 1.0}}), omega=0)
    assert R.rendered_text(log) == "Person A had an injury after the fall."
    byfam = {e.family: e for e in log.edits}
    assert byfam["HEALTH"].node == "mid" and byfam["HEALTH"].original == "a broken arm"
    assert byfam["BASE"].node == "(lister)"              # the lister's own replacement, unchanged
    assert log.oov == 0 and log.gate_first_try is None  # no gate was given


def test_a_value_outside_the_lattice_goes_to_top():
    log = R.render_document(doc_one("pool-only"), TEXT, tgt({"leaf": {"mid": 1.0}}), omega=0)
    assert log.oov == 1 and [e.node for e in log.edits if e.family == "HEALTH"] == ["top"]
    assert R.ROOT_MARK in R.rendered_text(log) and "a health matter" not in R.rendered_text(log)
    old = R.render_document(doc_one("pool-only"), TEXT, tgt({"leaf": {"mid": 1.0}}), omega=0,
                            root_as_mark=False)
    assert "a health matter" in R.rendered_text(old)
    log2 = R.render_document(doc_one(None), TEXT, tgt({"leaf": {"mid": 1.0}}), omega=0)
    assert log2.oov == 1


def test_the_gate_walks_up_to_the_parent_then_to_top():
    rejected = {"a broken arm", "an injury"}

    def gate(premise, hypothesis):
        return not any(p in hypothesis for p in rejected)

    log = R.render_document(doc_one(), TEXT, tgt({"leaf": {"leaf": 1.0}}), omega=0, gate=gate,
                            root_as_mark=False)
    e = [x for x in log.edits if x.family == "HEALTH"][0]
    assert e.node == "top" and e.gate_tries == 3 and log.gate_backoffs == 2
    assert log.gate_first_try == 0.0
    log2 = R.render_document(doc_one(), TEXT, tgt({"leaf": {"top": 1.0}}), omega=0, gate=gate,
                             root_as_mark=False)
    assert log2.gate_first_try == 1.0 and log2.gate_backoffs == 0      # the root's phrase passes here


def test_the_root_is_gated_too_and_falls_back_to_a_mark():
    """The root's phrase asserts the family ("a health matter"), so it can be false; it used to be exempt.
    An independent judge found half of the gated release false on 2026-11-16, largely for this reason."""
    def gate(premise, hypothesis):
        return not any(p in hypothesis for p in ("a broken arm", "an injury", "a health matter"))

    log = R.render_document(doc_one(), TEXT, tgt({"leaf": {"leaf": 1.0}}), omega=0, gate=gate,
                            root_as_mark=False)
    e = [x for x in log.edits if x.family == "HEALTH"][0]
    assert e.surface == R.ROOT_MARK and e.node == "top" and e.why == "root not entailed"
    assert log.gate_marked == 1 and R.ROOT_MARK in R.rendered_text(log)
    # an out-of-lattice value goes to the root, and is now checked as well
    log2 = R.render_document(doc_one("pool-only"), TEXT, tgt({"leaf": {"mid": 1.0}}), omega=0, gate=gate,
                             root_as_mark=False)
    assert [x.surface for x in log2.edits if x.family == "HEALTH"] == [R.ROOT_MARK]



def test_the_root_is_released_as_the_mark_by_default():
    """The root releases nothing, so it is written as the mark, not as the family's phrase: drawn there,
    or reached by backing off, with or without a gate (2026-11-16, gpt-4.1 judge 83.3% -> 90.6% true)."""
    drawn = R.render_document(doc_one(), TEXT, tgt({"leaf": {"top": 1.0}}), omega=0)
    e = [x for x in drawn.edits if x.family == "HEALTH"][0]
    assert e.surface == R.ROOT_MARK and e.node == "top" and e.why == "root released as the mark"
    assert "a health matter" not in R.rendered_text(drawn)

    def gate(premise, hypothesis):
        return not any(p in hypothesis for p in ("a broken arm", "an injury"))

    walked = R.render_document(doc_one(), TEXT, tgt({"leaf": {"leaf": 1.0}}), omega=0, gate=gate)
    e = [x for x in walked.edits if x.family == "HEALTH"][0]
    assert e.surface == R.ROOT_MARK and e.node == "top" and e.gate_tries == 2
    assert walked.gate_backoffs == 2 and walked.gate_marked == 1
    # a node below the root is still written as its phrase
    kept = R.render_document(doc_one(), TEXT, tgt({"leaf": {"mid": 1.0}}), omega=0)
    assert R.rendered_text(kept) == "Person A had an injury after the fall."


TEXT2 = "Mr X had a broken arm and a bruise. The broken arm healed."


def doc_two():
    sp = lambda s: [TEXT2.find(s), TEXT2.find(s) + len(s)]   # noqa: E731
    return {"doc_id": "d2", "items": [
        {"expr": "a broken arm", "conf": 1.0, "spans": [sp("a broken arm")], "family": "HEALTH", "value": "leaf"},
        {"expr": "a bruise", "conf": 1.0, "spans": [sp("a bruise")], "family": "HEALTH", "value": "other"},
        {"expr": "The broken arm", "conf": 1.0, "spans": [sp("The broken arm")], "family": "HEALTH",
         "value": "leaf"}]}


def test_a_sentence_is_gated_with_all_of_its_edits_in():
    """Each edit entailed on its own does not make the sentence true with both in it."""
    def gate(premise, hypothesis):
        return hypothesis.count("injury") < 2          # "an injury and an injury" is the failure

    q = {"leaf": {"mid": 1.0}, "other": {"mid": 1.0}}
    log = R.render_document(doc_two(), TEXT2, tgt(q), omega=0, gate=gate)
    out = R.rendered_text(log)
    assert out.count("injury") == 1, out                 # one of the two entities was taken back a step
    assert log.gate_joint_backoffs >= 1
    nodes = sorted(e.node for e in log.edits if e.family == "HEALTH")
    assert "mid" in nodes and "top" in nodes


def test_backing_off_for_one_sentence_is_rechecked_in_the_entitys_other_sentences():
    """Coarsening is not monotone in context: the root can fail where a finer node passed.  An entity backed
    off for one sentence must be re-checked everywhere it occurs, and is one node in all of them."""
    def gate(premise, hypothesis):
        return hypothesis.count("injury") < 2 and "health matter healed" not in hypothesis

    q = {"leaf": {"mid": 1.0}, "other": {"mid": 1.0}}
    log = R.render_document(doc_two(), TEXT2, tgt(q), omega=0, gate=gate)
    arm = [e for e in log.edits if e.family == "HEALTH" and e.value == "leaf"]
    assert len(arm) == 2 and all(e.surface == R.ROOT_MARK for e in arm), R.rendered_text(log)
    assert len({e.node for e in arm}) == 1                # still one released node for the entity
    assert log.gate_marked == 2
    bruise = [e for e in log.edits if e.family == "HEALTH" and e.value == "other"]
    assert bruise[0].node == "mid"                        # the other entity kept its node


def test_no_gate_no_mark_and_no_joint_pass():
    log = R.render_document(doc_two(), TEXT2, tgt({"leaf": {"mid": 1.0}, "other": {"mid": 1.0}}), omega=0)
    assert log.gate_marked == 0 and log.gate_joint_backoffs == 0
    assert R.ROOT_MARK not in R.rendered_text(log)


def test_the_gate_sees_the_sentence_not_the_document():
    seen = []

    def gate(premise, hypothesis):
        seen.append((premise, hypothesis))
        return True

    R.render_document(doc_one(), TEXT, tgt({"leaf": {"mid": 1.0}}), omega=0, gate=gate)
    premise, hypothesis = seen[0]
    assert premise == TEXT and "an injury" in hypothesis and "a broken arm" not in hypothesis


def test_phrase_fallback_is_called_only_when_the_rule_left_the_form_alone():
    calls = []

    def fallback(span, node, phrase):
        calls.append((span, node, phrase))
        return "INFLECTED"

    plural = {"doc_id": "d1", "items": [{"expr": "the Kurds", "conf": 1.0, "spans": [[0, 9]],
                                         "family": "ETHNIC", "value": "leaf"}]}
    t = {"ETHNIC": R.Target("ETHNIC", lat3(), {**PHRASES, "leaf": "Kurdish"}, {"leaf": {"leaf": 1.0}})}
    log = R.render_document(plural, "the Kurds live there.", t, omega=0, phrase_fallback=fallback)
    assert calls and log.edits[0].surface == "INFLECTED"
    # a phrase the rule did inflect must not reach the fallback
    calls.clear()
    R.render_document(doc_one(), TEXT, tgt({"leaf": {"mid": 1.0}}), omega=0, phrase_fallback=fallback)
    assert calls == []


# ----------------------------------------------------------- the three bugs the build run of 30/10 found
def test_an_edit_takes_in_the_determiner_the_span_left_behind():
    """Otherwise "the " + "an occupation" renders as "the an occupation" (001-58496)."""
    text = "On May 2009 the President of the Second Section decided."
    a, b = text.index("President"), text.index(" decided")
    assert text[R.extend_determiner(text, a, b):b] == "the President of the Second Section"
    assert R.fit("an occupation", text[R.extend_determiner(text, a, b):b], text, a - 4) == "the occupation"
    assert R.extend_determiner("x Court of Cassation y", 2, 20) == 2       # no determiner to take
    assert R.extend_determiner(text, a, b, floor=a) == a                   # never across the previous edit


def test_article_only_spans_are_dropped_and_pronoun_spans_kept_for_base():
    items = [{"expr": "the", "conf": 1.0, "spans": [[0, 3]], "family": "BASE", "replacements": {"the": 1}},
             {"expr": "her", "conf": 1.0, "spans": [[4, 7]], "family": "BASE", "replacements": {"their": 1}},
             {"expr": "her", "conf": 1.0, "spans": [[8, 11]], "family": "SEX"},
             {"expr": "a court", "conf": 1.0, "spans": [[12, 19]], "family": "ORG"}]
    kept = [it["expr"] for it, _ in R.choose_spans(items, targets=["SEX", "ORG"])]
    assert kept == ["her", "a court"]                     # "the" always goes; "her" stays only for BASE


def test_the_fallback_is_only_for_a_plural_span_with_a_proper_noun_phrase():
    """A determiner mismatch is no trouble by itself: "1993" → "the 1990s" is right (build 2026-10-30)."""
    assert R._needs_inflection("the Kurds", "Kurdish")
    assert not R._needs_inflection("1993", "the 1990s")
    assert not R._needs_inflection("the Republic of Turkey", "Turkey")
    assert not R._needs_inflection("the medical reports", "a contact with health services")
    assert not R._needs_inflection("hepatitis C", "viral hepatitis")


def test_phrase_fallback_drops_a_thinking_block_and_refuses_an_invention():
    """Qwen3 emits <think>…</think> unless told not to; the first run put "<think>" in the text (30/10)."""
    from rtg.text.gate import THINKING_OFF, clean_phrase

    assert THINKING_OFF == {"chat_template_kwargs": {"enable_thinking": False}}
    assert clean_phrase("<think>\nLet me see.\n</think>\nKurds", "Kurdish") == "Kurds"
    assert clean_phrase("<think>", "Kurdish") == "Kurdish"            # nothing but a stray tag
    assert clean_phrase('"Kurds"', "Kurdish") == "Kurds"
    assert clean_phrase("Kurds\nand some chatter", "Kurdish") == "Kurds"
    assert clean_phrase("", "Kurdish") == "Kurdish"
    assert clean_phrase("a very long explanation of why this phrase cannot be inflected at all",
                        "Kurdish") == "Kurdish"


# ------------------------------------------------------------------------- span shape (build 2026-10-30)
def test_a_span_is_trimmed_towards_its_noun_phrase():
    t2 = "He was born in 1977 in Gdansk."
    assert t2[slice(*R.trim_span(t2, t2.index("born"), t2.index(" in Gdansk")))] == "1977"
    t3 = "the Court of Appeal (no. III-2 STS 1/08) ruled"
    assert t3[slice(*R.trim_span(t3, 0, 40))] == "the Court of Appeal (no. III-2 STS 1/08)"
    assert R.sentence_break("Art. 6 of the Convention") is None     # an abbreviation ends no sentence
    assert R.sentence_break("One. Two") == 3


def test_np_shape_flags_clauses_and_not_long_noun_phrases():
    assert R.np_shape("a broken arm") is None
    assert R.np_shape("the Court of Appeal (no. III-2 STS 1/08)") is None
    assert R.np_shape("the decision taken by the court") is None    # a participle sits inside an NP
    assert R.np_shape("of Roma descent.") is None                   # a trailing full stop only
    assert R.np_shape("Rowe and Johnson were black") == "has a finite verb"
    assert R.np_shape("had not been a member of any political party") == "has a finite verb"
    assert R.np_shape("were black. Three men") == "crosses a sentence"


def test_a_noun_phrase_beats_a_longer_clause():
    """001-142636: the clause span beat the "political party" inside it, and ⊤ then asserted the
    affiliation the clause denies."""
    text = "He had not been a member of any political party at the time."
    items = [{"expr": "had not been a member of any political party", "conf": 1.0, "spans": [[3, 46]],
              "family": "POLITICS", "value": None, "replacements": {"[POLITICAL OPINION]": 6}},
             {"expr": "any political party", "conf": 0.6, "spans": [[27, 46]], "family": "POLITICS"}]
    kept = [it["expr"] for it, _ in R.choose_spans(items, targets=["POLITICS"], text=text)]
    assert kept == ["any political party"]
    # with no target family declared the old longest-wins order stands, so the base condition is untouched
    assert [it["expr"] for it, _ in R.choose_spans(items, text=text)][0].startswith("had not been")


def test_a_clause_is_redacted_rather_than_sent_to_top():
    text = "Rowe and Johnson were black. Three men lived there."
    doc = {"doc_id": "d2", "items": [{"expr": "Rowe and Johnson were black", "conf": 1.0,
                                      "spans": [[0, 27]], "family": "HEALTH", "value": None,
                                      "replacements": {"[HEALTH]": 3}}]}
    log = R.render_document(doc, text, tgt({"leaf": {"mid": 1.0}}), omega=0)
    assert log.redacted == 1 and log.oov == 0
    e = log.edits[0]
    assert (e.node, e.why, e.surface) == ("(redacted)", "has a finite verb", "[HEALTH]")
    assert "a health matter" not in R.rendered_text(log)      # ⊤ would have asserted one


def test_a_missing_value_is_counted_apart_from_a_pool_oov():
    log = R.render_document(doc_one(None), TEXT, tgt({"leaf": {"mid": 1.0}}), omega=0)
    assert log.oov == 1 and log.no_value == 1
    log2 = R.render_document(doc_one("pool-only"), TEXT, tgt({"leaf": {"mid": 1.0}}), omega=0)
    assert log2.oov == 1 and log2.no_value == 0


def test_a_month_or_a_name_is_not_a_finite_verb():
    """A case-insensitive test redacted 381 dates on the first try, every one of them a May."""
    assert R.np_shape("15 May 1998") is None
    assert R.np_shape("Suvi Do") is None                  # a village in Kosovo, not "do"
    assert R.np_shape("Can Yucel") is None                # a name, not "can"
    assert R.np_shape("9 am") is None
    assert R.np_shape("the applicant may appeal") == "has a finite verb"


def test_a_quantifier_replaces_the_phrases_own_article():
    """Letting a noun phrase win exposed this: "political party" under "any" read "any a political …"."""
    assert R.fit("a political organisation", "political party") == "a political organisation"
    assert R.fit("a political organisation", "any political party") == "any political organisation"
    assert R.fit("a court", "no court") == "no court"
    assert R.fit("an occupation", "each judge") == "each occupation"
    text = "He had not been a member of any political party at the time."
    a = text.index("political party")
    assert text[R.extend_determiner(text, a, a + 15):a + 15] == "any political party"


def test_a_date_edit_owns_the_preposition_that_governs_it():
    """The build read "on August 2004" 5 625 times: "on" governs a day, "in" a month or wider."""
    t = "On 12 October 2005 the Court gave judgment."
    a = t.index("12")
    assert R.extend_preposition(t, a, a + 15) == 0          # the edit pulls back over "On"
    assert R.extend_preposition(t, a, a + 15, floor=a) == a  # never across the previous edit
    span = "on 12 October 2005"
    assert R.phrase_for("DATETIME", "m", {"m": "October 2005"}, span) == "in October 2005"
    assert R.phrase_for("DATETIME", "d", {"d": "12 October 2005"}, span) == "on 12 October 2005"
    assert R.phrase_for("DATETIME", "y", {"y": "the 2000s"}, span) == "in the 2000s"
    assert R.phrase_for("DATETIME", "t", {"t": "a date"}, span) == "on a date"   # ⊤ names no month
    assert R.phrase_for("DATETIME", "m", {"m": "October 2005"}, "12 October 2005") == "October 2005"


def test_a_determiner_just_outside_the_edit_is_not_doubled():
    """The lister rewrites "his" to "their" and owns those characters, so the edit cannot take them."""
    assert R.fit("an occupation", "Agent", lead_det=True) == "occupation"
    assert R.fit("an occupation", "Agent", lead_det=False) == "an occupation"
    assert R.fit("a court", "the Court", lead_det=True) == "the court"   # its own determiner still wins


def test_the_gate_decides_once_per_entity():
    """One entity, two sentences, the gate refuses the node in the second only.  Judged per mention the
    entity would be released at two nodes, which a one-node certificate cannot describe, so all of its
    mentions must back off together."""
    text = "Mr X had a broken arm. The doctor saw a broken arm again."
    doc = {"doc_id": "d1", "items": [
        {"expr": "a broken arm", "conf": 1.0, "spans": [[9, 21], [37, 49]], "family": "HEALTH",
         "value": "leaf"}]}
    second = text.index("The doctor")

    def gate(premise, hypothesis):
        return "The doctor" not in premise               # refuses anything in the second sentence

    ent = R.render_document(doc, text, tgt({"leaf": {"leaf": 1.0}}), omega=0, gate=gate)
    nodes = {e.node for e in ent.edits if e.family == "HEALTH"}
    assert len(nodes) == 1 and nodes == {"top"}           # every mention backed off, together
    men = R.render_document(doc, text, tgt({"leaf": {"leaf": 1.0}}), omega=0, gate=gate, gate_unit="mention")
    assert {e.node for e in men.edits if e.family == "HEALTH"} == {"leaf", "top"}   # the old, leaky way
    assert all(e.start < second for e in men.edits if e.family == "HEALTH" and e.node == "leaf")


# ------------------------------------------------------------- the two nesting fixes of 2026-11-10 (E0 row 6)
def test_a_valued_span_is_not_swallowed_by_a_longer_span_that_claims_nothing():
    """The overlap rule that broke Λ's nesting: length alone used to decide.

    On r1-build, `the Austrian courts` (ORG, orgtype:court) lost to `the Austrian courts' decisions`, a
    base extent carrying no value, as soon as τ fell far enough to admit it — so the entity lost a mention
    at the higher λ and the gate let it keep a finer node than at the lower λ.
    """
    from rtg.text.render import choose_spans

    text = "The applicant challenged the Austrian courts' decisions before this Court."
    a = text.index("the Austrian courts")
    valued = {"expr": "the Austrian courts", "family": "ORG", "value": "orgtype:court", "conf": 0.5,
              "spans": [[a, a + len("the Austrian courts")]]}
    longer = {"expr": "the Austrian courts' decisions", "family": "BASE", "value": None, "conf": 0.17,
              "spans": [[a, a + len("the Austrian courts' decisions")]]}

    chosen = choose_spans([longer, valued], targets=["ORG"], text=text)
    assert [it["family"] for it, _sp in chosen] == ["ORG"], "the valued span has to win the overlap"

    # and the rule is about carrying a value, not about being short: with no value to protect, length wins
    unvalued = {**valued, "value": None}
    chosen = choose_spans([longer, unvalued], targets=["ORG"], text=text)
    assert [it["family"] for it, _sp in chosen] == ["BASE"]


def test_the_lambda_floor_never_lets_a_higher_lambda_release_a_finer_node():
    from rtg.text.render import coarser
    from rtg.lattices_text import load
    from rtg.lattices_r1 import OUT

    lat, _render, _prior = load(OUT / "r1_org.json")
    value = next(iter(lat.values))
    chain = lat.ancestors(value, inclusive=True)
    assert len(chain) >= 2, "an ORG value should sit below ⊤"
    fine, coarse = chain[0], chain[-1]

    assert coarser(lat, fine, coarse) == coarse        # the floor wins when it is the coarser of the two
    assert coarser(lat, coarse, fine) == coarse        # and the order of the arguments does not matter
    assert coarser(lat, fine, fine) == fine            # equal nodes are left alone
    assert coarser(lat, coarse, coarse) == coarse


def test_update_floors_keeps_the_finest_node_the_entity_was_released_at():
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "experiments"))
    from run_text import update_floors
    from rtg.lattices_text import load
    from rtg.lattices_r1 import OUT

    lat, _render, _prior = load(OUT / "r1_org.json")
    value = next(iter(lat.values))
    chain = lat.ancestors(value, inclusive=True)
    fine, coarse = chain[0], chain[-1]
    lattices = {"ORG": lat}

    docs = [{"doc_id": "d1"}]
    rows = [[{"family": "ORG", "value": value, "node": coarse},
             {"family": "ORG", "value": value, "node": fine},     # a second mention, released finer
             {"family": "BASE", "value": None, "node": "(lister)"}]]
    floors: dict = {}
    update_floors(floors, docs, rows, lattices)
    assert floors == {("d1", "ORG", value): fine}, "the attacker reads the finest mention, so that is the floor"

    # the sequence that broke the 400-document render: fine at λ1, the gate pushes it to ⊤ at λ3, and the
    # floor has to follow it up — keeping λ1's finer node let λ6 release finer than λ3 (16 entities)
    update_floors(floors, docs, [[{"family": "ORG", "value": value, "node": coarse}]], lattices)
    assert floors[("d1", "ORG", value)] == coarse, "across λ the floor tracks the last release, not the finest"

    # and an entity absent from a λ keeps the floor it had, for when it comes back
    update_floors(floors, docs, [[{"family": "ORG", "value": "other", "node": coarse}]], lattices)
    assert floors[("d1", "ORG", value)] == coarse


def test_the_edit_records_the_draw_separately_from_the_node_the_gate_saw():
    """``first_node`` is post-lift, post-floor; the draw is ``drawn``, and conflating them misleads.

    The λ report's old "sampled ⊤" column read ``first_node`` and called it the draw.  On the 326-document
    build that column goes 0.084 at λ1 to 0.498 at λ2, which reads as the floor having destroyed half the
    utility — it had not, the floor is simply applied before the gate and the column was measuring the
    gate's input.  Keeping the two fields apart is what makes the report honest, so pin that they can
    differ and that ``first_node`` is the coarser one.
    """
    from rtg.text.render import Edit, coarser
    from rtg.lattices_text import load
    from rtg.lattices_r1 import OUT

    lat, _render, _prior = load(OUT / "r1_org.json")
    value = next(v for v in lat.values if len(lat.ancestors(v, inclusive=True)) >= 3)
    chain = lat.ancestors(value, inclusive=True)
    fine, mid = chain[0], chain[1]

    # what a λ point with a floor at ``mid`` produces: the draw stays fine, the gate is handed ``mid``
    handed = coarser(lat, fine, mid)
    e = Edit(0, 3, "ORG", value, handed, "the firm", "Acme", gate_tries=1,
             first_node=handed, drawn=fine)

    assert e.drawn == fine, "the draw is λ-independent and must survive the floor"
    assert e.first_node == mid, "the gate sees the floored node, not the draw"
    assert e.drawn != e.first_node, "a floored entity is exactly the case the old column got wrong"
    assert e.first_node in lat.ancestors(e.drawn, inclusive=True), "the floor only ever coarsens"


def test_the_drawn_field_defaults_empty_so_older_edit_files_still_tally():
    """Edit files written before ``drawn`` existed have no such key, and the report must not crash."""
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "experiments"))
    from render_run import tally

    tops = {"ORG": "top:org"}
    old = [[{"family": "ORG", "value": "v", "node": "top:org", "first_node": "top:org", "gate_tries": 1}]]
    per = tally(old, tops)
    assert per["ORG"]["gate_top"] == 1
    assert per["ORG"]["drawn_known"] == 0, "no draw recorded, so the drawn column must stay empty not zero"


# ------------------------------------------------------------------- entering the lattice above the leaf
# The DATETIME and LOC value spaces were induced from build, so out of sample a third of their items carry a
# value the lattice has never seen.  Those used to go to ⊤; now they enter at the finest ancestor with a q
# row.  HEALTH has no such rule, which ``test_a_value_outside_the_lattice_goes_to_top`` above still pins.
DATE_TEXT = "Mr X was arrested on 9 April 2008 in the town."

DATE_PHRASES = {"month:2008-04": "April 2008", "year:2008": "2008", "month:2008-05": "May 2008",
                "decade:2000s": "the 2000s", "top:date": "a date"}


def date_tgt(q):
    lat = Lattice.from_value_paths(
        {"month:2008-04": ["year:2008", "decade:2000s", "top:date"],
         "month:2008-05": ["year:2008", "decade:2000s", "top:date"]},
        cost={"month:2008-04": 1.0, "month:2008-05": 1.0, "year:2008": 2.0,
              "decade:2000s": 3.0, "top:date": 4.0})
    return {"DATETIME": R.Target("DATETIME", lat, DATE_PHRASES, q)}


def date_doc(value):
    return {"doc_id": "d9", "items": [
        {"expr": "9 April 2008", "conf": 1.0, "spans": [[21, 33]], "family": "DATETIME", "value": value}]}


def test_an_unseen_day_enters_at_its_month_instead_of_top():
    log = R.render_document(date_doc("day:2008-04-09"), DATE_TEXT,
                            date_tgt({"month:2008-04": {"month:2008-04": 1.0}}), omega=0)
    e = [x for x in log.edits if x.family == "DATETIME"][0]
    assert e.node == "month:2008-04" and e.value == "day:2008-04-09"
    assert e.entry == "month:2008-04"           # provenance: the value is still the day it really was
    assert log.entered_above == 1 and log.oov == 0
    # the render layer also fixes the preposition when the granularity changes: "on" a day, "in" a month
    assert R.rendered_text(log) == "Mr X was arrested in April 2008 in the town."


def test_an_unseen_day_falls_through_to_the_year_when_its_month_is_absent():
    log = R.render_document(date_doc("day:2008-07-01"), DATE_TEXT,
                            date_tgt({"year:2008": {"year:2008": 1.0}}), omega=0)
    e = [x for x in log.edits if x.family == "DATETIME"][0]
    assert e.node == "year:2008" and e.entry == "year:2008" and log.entered_above == 1


def test_an_unseen_day_with_no_ancestor_row_still_goes_to_top():
    log = R.render_document(date_doc("day:1961-02-02"), DATE_TEXT,
                            date_tgt({"month:2008-04": {"month:2008-04": 1.0}}), omega=0)
    e = [x for x in log.edits if x.family == "DATETIME"][0]
    assert e.node == "top:date" and e.entry == "" and log.oov == 1 and log.entered_above == 0


def test_a_value_the_lattice_has_is_untouched_and_records_no_entry():
    log = R.render_document(date_doc("month:2008-04"), DATE_TEXT,
                            date_tgt({"month:2008-04": {"year:2008": 1.0}}), omega=0)
    e = [x for x in log.edits if x.family == "DATETIME"][0]
    assert e.node == "year:2008" and e.entry == "" and log.entered_above == 0 and log.oov == 0


def test_two_unseen_days_of_one_month_stay_two_entities():
    """The draw is keyed on the original value, so one month's days do not collapse into one draw."""
    assert R.crn_u("d9", "DATETIME", "day:2008-04-09", 0) != R.crn_u("d9", "DATETIME", "day:2008-04-21", 0)
