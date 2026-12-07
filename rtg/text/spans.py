"""Locate a lister's expressions in the document (docs/experiments.md §4.1).

The lister is told to copy expressions verbatim, but Qwen3-8B often rewrites them ("a full vegetarian diet"
for "vegetarian diet", "the applicant's alleged Islamic religious beliefs and practices") or repeats the worked
answer of the prompt's example.  ``locate_expression`` tries, in order: exact; case-insensitive; without a
leading determiner or possessive; the longest word n-gram of the expression that occurs in the text (n ≥ 2,
or a single content word of ≥ 6 letters).  It reports which step matched, so that a consumer that rewrites
the text (render) can accept only the strict steps while recall diagnostics accept all.  Expressions of the
prompt's own examples are never located.
"""

from __future__ import annotations

import re
from typing import Iterable, List, Optional, Tuple

from ..data.tab import locate

STRICT = ("exact", "case", "determiner")
_DET = re.compile(r"^(?:a|an|the|his|her|their|its|this|that|the applicant's|the applicants'|applicant's)\s+", re.I)
_STOP = {"the", "a", "an", "of", "and", "or", "in", "on", "at", "to", "his", "her", "their", "its", "was", "were",
         "is", "are", "be", "been", "by", "for", "with", "from", "as", "that", "this", "applicant", "applicant's",
         "applicants", "who", "which", "had", "has", "have"}


def example_expressions() -> set:
    """Every expression of the worked answers the lister's prompts show (v6 demo + the second example)."""
    from .lister_prompts import DEMO_V5

    from .lister import NEW_HEADINGS

    out = set()
    for demo in list(DEMO_V5.values()) + [d for _, d, _, _ in NEW_HEADINGS.values()]:
        for line in demo.split("\n"):
            if "=>" in line:
                out.add(line.split("=>")[0].strip())
    return out


def locate_expression(text: str, expr: str, examples: Iterable[str] = ()) -> Tuple[List[Tuple[int, int]], Optional[str]]:
    """(spans, step) — step is exact | case | determiner | ngram, or None if not found."""
    e = expr.strip()
    if not e or e in set(examples):
        return [], None
    for step, cand, ic in (("exact", e, False), ("case", e, True)):
        sp = locate(text, [cand], ignore_case=ic)
        if sp:
            return sp, step
    e2 = _DET.sub("", e).strip()
    if e2 and e2 != e:
        sp = locate(text, [e2], ignore_case=True)
        if sp:
            return sp, "determiner"
    words = e2.split()
    for n in range(len(words) - 1, 0, -1):
        for i in range(len(words) - n + 1):
            gram = words[i:i + n]
            if all(w.lower().strip(",.;:") in _STOP for w in gram):
                continue
            if n == 1 and len(gram[0].strip(",.;:")) < 6:
                continue
            sp = locate(text, [" ".join(gram)], ignore_case=True)
            if sp:
                return sp, "ngram"
    return [], None
