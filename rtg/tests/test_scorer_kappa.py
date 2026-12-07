import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "experiments"))

import scorer_kappa as K  # noqa: E402
from rtg.lattice import Lattice  # noqa: E402


def lattice():
    parent = {"a": "mid", "mid": "top", "top": None}
    return Lattice(values=["a"], nodes=list(parent), parent=parent, valid={("a", "a"), ("mid", "a"), ("top", "a")})


def test_the_judge_is_shown_the_value_and_its_parent_in_the_lattices_words():
    p = {"family": "ORG", "value": "a", "guess": "Berlin Regional Court"}
    text = K.lattice_prompt(p, {"ORG": lattice()}, {"ORG": {"a": "a court", "mid": "a public authority"}})
    assert "True fact: a court\nBroader fact: a public authority\nGuess: Berlin Regional Court" in text


def test_an_answer_gives_its_label_or_none():
    assert K.parse_answer("exact") == "exact" and K.parse_answer(" 'Broader'.\n") == "broader"
    assert K.parse_answer("No") == "no" and K.parse_answer("I cannot tell") is None


def test_the_reasoning_judge_is_asked_the_same_pair_and_read_from_its_last_answer():
    p = {"family": "ORG", "value": "a", "guess": "a tribunal"}
    text = K.lattice_prompt(p, {"ORG": lattice()}, {"ORG": {"a": "a court", "mid": "a public authority"}}, reason=True)
    assert "Guess: a tribunal\n\nReason it through" in text and text.endswith("ANSWER: no.")
    assert K.parse_reasoned("It is no broader.\nANSWER: exact") == "exact"
    assert K.parse_reasoned("Answer: **broader**") == "broader"
    assert K.parse_reasoned("ANSWER: no\nwait\nANSWER: exact") == "exact"
    assert K.parse_reasoned("I would need more context") is None


def test_a_fresh_draw_leaves_out_the_pairs_already_used():
    p = {"doc_id": "d", "family": "ORG", "original": "The Court", "guess": "A Court"}
    assert K.pair_key(p) == ("d", "ORG", "the court", "a court")
