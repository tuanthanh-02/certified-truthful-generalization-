"""Tests for rtg/text/spans.py (locating rewritten lister expressions)."""

import os
import sys

import pytest


from rtg.text.spans import STRICT, example_expressions, locate_expression  # noqa: E402

TEXT = "The applicant was put on a vegetarian diet. He had two long bruises on his left arm. Bruises were seen."


@pytest.mark.parametrize("expr,step", [
    ("vegetarian diet", "exact"), ("Vegetarian Diet", "case"), ("the vegetarian diet", "determiner"),
    ("a full vegetarian diet", "ngram"), ("two long bruises on his left leg", "ngram"),
    ("The applicant", "exact"), ("the applicant", "case"), ("on his", "exact"), ("of the", None),
    ("xyz unrelated words", None), ("a", "exact"), ("as", None),       # whole words only: "as" is not in "was"
])
def test_locate_steps(expr, step):
    spans, got = locate_expression(TEXT, expr)
    assert got == step and (bool(spans) == (step is not None))


def test_whole_words_only():
    from rtg.data.tab import locate
    assert locate("the theme of he", ["he"]) == [(13, 15)]
    assert locate("(Anglican) Church", ["(Anglican) Church"]) == [(0, 17)]


def test_ngram_skips_stopword_only_and_short_single_words():
    assert locate_expression(TEXT, "the cat of the house")[1] is None        # "the", "of" only; "house" absent
    spans, step = locate_expression(TEXT, "severe bruises")                 # "bruises" ≥ 6 letters
    assert step == "ngram" and len(spans) == 2


def test_example_expressions_are_never_located():
    ex = example_expressions()
    assert {"a fractured rib", "post-traumatic stress disorder", "Bergstad"} <= ex
    assert locate_expression("He had a fractured rib.", "a fractured rib", ex) == ([], None)
    assert "ngram" not in STRICT
