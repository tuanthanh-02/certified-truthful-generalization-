"""A0, A1 and A2: the levels must differ only in what the adversary is told."""

import pytest

from rtg.text.adversaries import (PSPAN_A0, Slot, example_block, policy_block, prompt_for)


def slots():
    return [Slot(1, "a disease or disorder", "diabetes", "HEALTH", "d1", "icd:GRPdisease"),
            Slot(2, "a place", "Ankara", "LOC", "d1", "loc:TUR")]


class Lat:
    def __init__(self, values):
        self.values = list(values)


def fixtures():
    lat = {"HEALTH": Lat(["diabetes", "asthma", "a broken leg"]), "LOC": Lat(["Ankara", "Izmir"])}
    prior = {"HEALTH": {"diabetes": 0.5, "asthma": 0.3, "a broken leg": 0.2},
             "LOC": {"Ankara": 0.6, "Izmir": 0.4}}
    q = {"HEALTH": {"diabetes": {"icd:GRPdisease": 1.0}, "asthma": {"icd:GRPdisease": 1.0},
                    "a broken leg": {"icd:GRPinjury": 1.0}},
         "LOC": {"Ankara": {"loc:TUR": 1.0}, "Izmir": {"loc:TUR": 1.0}}}
    return lat.get, prior.get, q.get


def test_a0_is_unchanged_by_the_arrival_of_a1_and_a2():
    """The bake-off that chose P measured *this* prompt; if adding levels moves it, the choice moves too."""
    text = "The applicant had a disease or disorder and lived in a place."
    a0 = prompt_for(text, slots())
    assert a0 == PSPAN_A0.format(document=a0.split("DOCUMENT\n", 1)[1].split("\n\nSLOTS")[0],
                                 slots=a0.split("SLOTS\n", 1)[1].split("\n\nAnswer")[0])
    assert "HOW THE REWRITING WORKS" not in a0 and "EXAMPLES FROM OTHER DOCUMENTS" not in a0


def test_a1_adds_the_policy_and_a2_adds_examples_without_rewording_a0():
    """The levels must differ only in what is *added*.

    This asserted a prefix until the blocks moved before the answer-format instruction (so that the
    question is not buried mid-prompt), which made A1 stop being a prefix of A0 while still saying
    everything A0 says.  The durable form is containment of A0's parts, in order, plus strict growth.
    """
    text = "The applicant had a disease or disorder and lived in a place."
    lat, prior, q = fixtures()
    pol = policy_block(slots(), q, lat, prior)
    exs = example_block([("d2", "a place", "Istanbul"), ("d1", "a place", "Ankara")], exclude_doc="d1")
    a0 = prompt_for(text, slots())
    a1 = prompt_for(text, slots(), policy=pol)
    a2 = prompt_for(text, slots(), policy=pol, examples=exs)

    def contains_in_order(whole, parts):
        at = 0
        for part in parts:
            i = whole.find(part, at)
            if i < 0:
                return False
            at = i + len(part)
        return True

    a0_parts = [p for p in a0.split("\n\n") if p.strip()]
    for bigger in (a1, a2):
        assert contains_in_order(bigger, a0_parts), "a level dropped or reworded part of A0"
    assert len(a1) > len(a0) and len(a2) > len(a1)
    assert "HOW THE REWRITING WORKS" in a1 and "EXAMPLES FROM OTHER DOCUMENTS" not in a1
    assert "EXAMPLES FROM OTHER DOCUMENTS" in a2


def test_the_policy_block_gives_the_posterior_the_adversary_could_compute_itself():
    """Kerckhoffs: the rule is published, so withholding the posterior makes the adversary incompetent,
    not weaker, and §4.6 wants the strong version."""
    lat, prior, q = fixtures()
    out = policy_block(slots(), q, lat, prior)
    # HEALTH: diabetes 0.5 and asthma 0.3 both map to GRPdisease, so 0.5/0.8 and 0.3/0.8.  The second is
    # 0.37499999… in floating point, so it prints 37% and the two shares read 99% together: each is
    # rounded on its own, which is honest, and an attacker loses nothing to the missing point.
    assert '"diabetes" 62%' in out and '"asthma" 37%' in out
    assert "a broken leg" not in out, "a value that cannot produce the printed node must not be listed"
    assert '"Ankara" 60%' in out and '"Izmir" 40%' in out


def test_the_policy_block_truncates_and_says_so():
    """DATETIME has 4 037 values; an untruncated table fits in no prompt, and a silent cut would lie."""
    n = 40
    vals = [f"v{i}" for i in range(n)]
    lat = {"F": Lat(vals)}.get
    prior = {"F": {v: 1.0 / n for v in vals}}.get
    q = {"F": {v: {"r": 1.0} for v in vals}}.get
    s = [Slot(1, "something", "v0", "F", "d1", "r")]
    out = policy_block(s, q, lat, prior, top=12)
    assert out.count(";") >= 12
    assert "more," in out and "together" in out, "a truncated table must declare the remainder"


def test_examples_never_come_from_the_document_under_attack():
    """A pair from this document hands over an answer, and the measured risk would be of our own leak."""
    pairs = [("d1", "a place", "Ankara"), ("d2", "a place", "Istanbul"), ("d3", "a date", "1999")]
    out = example_block(pairs, exclude_doc="d1", k=8)
    assert "Ankara" not in out
    assert "Istanbul" in out and "1999" in out


def test_examples_are_deterministic_in_the_seed():
    pairs = [(f"d{i}", f"p{i}", f"o{i}") for i in range(20)]
    a = example_block(pairs, exclude_doc="", k=5, seed=3)
    b = example_block(pairs, exclude_doc="", k=5, seed=3)
    c = example_block(pairs, exclude_doc="", k=5, seed=4)
    assert a == b and a != c


def test_a_slot_carries_the_released_node_so_the_policy_can_be_looked_up():
    """Two nodes can render to the same words, so the phrase cannot stand in for the node."""
    from rtg.text.adversaries import slots_of

    class E:
        def __init__(self, fam, orig, surf, node, start):
            self.family, self.original, self.surface, self.node, self.start = fam, orig, surf, node, start

    out = slots_of([E("HEALTH", "diabetes", "a disease", "icd:GRPdisease", 0)], k=4, doc_id="d1")
    assert out and out[0].node == "icd:GRPdisease"


def test_the_policy_never_shows_the_lattices_internal_ids():
    """A1 must name phrases, not ``country:TUR`` or ``isco:26``.

    The first version printed the ids.  They are near-noise to an attacker, and worse, they are canonical
    *categories* while the gold is the wording the judgment used, so the extra information steered the
    model into the wrong vocabulary and A1 scored **below** A0 — 20.0% against 28.1% loose on build,
    2026-11-11.  A level with strictly more information cannot be weaker, so that was a fault, and this
    test is what stops it coming back.
    """
    lat, prior, q = fixtures()
    render = {"HEALTH": {"diabetes": "diabetes mellitus", "asthma": "asthma"},
              "LOC": {"Ankara": "Ankara", "Izmir": "Izmir"}}.get
    out = policy_block(slots(), q, lat, prior, render)
    assert "diabetes mellitus" in out, "the phrase, not the id"
    # a value id in this project always carries a namespace colon; a rendered phrase does not
    for token in out.replace('"', " ").split():
        assert ":" not in token or token.endswith(":"), f"an internal id reached the prompt: {token}"


def test_the_policy_tells_the_adversary_the_list_is_categories_not_words_to_copy():
    """Without that sentence the list reads as the answer, which is the fault that made A1 weaker."""
    from rtg.text.adversaries import PSPAN_POLICY

    assert "categories, not the words to copy" in PSPAN_POLICY
    assert "wording the original judgment" in PSPAN_POLICY


def test_the_answer_format_stays_last_in_a1_and_a2():
    """The thing being asked must not sit in the middle with a long table after it.

    The first A1/A2 appended the blocks to the end of the A0 prompt, which left the question and the
    output format buried before a table that can run to a dozen lines per slot.
    """
    text = "The applicant had a disease or disorder."
    lat, prior, q = fixtures()
    pol = policy_block(slots(), q, lat, prior)
    exs = example_block([("d2", "a place", "Istanbul")], exclude_doc="d1")
    for kw in ({"policy": pol}, {"policy": pol, "examples": exs}):
        out = prompt_for(text, slots(), **kw)
        fmt = out.index("Answer with JSON only")
        assert "HOW THE REWRITING WORKS" in out[:fmt], "the policy must come before the answer format"
        if "examples" in kw:
            assert "EXAMPLES FROM OTHER DOCUMENTS" in out[:fmt]
        assert out.rstrip().endswith("to go on."), "the format instruction must be the last thing said"


def test_the_policy_tells_the_adversary_to_follow_the_document_against_the_prior():
    """Measured on build: 42% of A1's answers copied the policy's mode and 69% of those were wrong."""
    from rtg.text.adversaries import PSPAN_POLICY

    assert "follow the document" in PSPAN_POLICY
    assert "not as an answer key" in PSPAN_POLICY
