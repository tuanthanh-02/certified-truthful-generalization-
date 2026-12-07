"""Sampling, rendering and the truthful gate (docs/experiments.md §4.4).

Input: a normalised document (rtg.text.normalize --task assemble), one ``Target`` per target family holding
its lattice, render phrases and the solved mechanism q*.  Output: the rewritten text plus a log of what each
span became and why.

Common random numbers.  r ~ q*(·|v) is drawn by inverse CDF from u = H(document, family, value, ω), so the
same span draws the same u for every ρ and every λ and the comparisons are paired.  The CDF runs over the
nodes in ``node_order`` — by cost, then by name — so a small u means a specific node whatever the support
turns out to be; with the support ordered arbitrarily, raising ρ would reshuffle the mapping and the pairing
would be lost.

Rendering.  The phrase of r is fitted to the span's grammatical form by ``fit``: the span's own determiner
replaces the phrase's article ("the Vienna Court of Appeal" + "a court" → "the court"), a plural span takes a
plural phrase, and a span that opens a sentence is capitalised.  ``fit`` is a rule; a caller may pass
``phrase_fallback`` (Qwen3-8B at T = 0, cached by (expression, r)) for the spans it cannot inflect.

Span shape.  A span is generalised only where it is a noun phrase, since a phrase cannot be substituted into
a clause slot without wrecking the sentence.  Extents are trimmed towards the noun phrase (``trim_span``), a
noun phrase outranks a longer clause in ``choose_spans``, and a clause that survives both is redacted with a
tag rather than generalised — ⊤ is not a safe fallback there, because it asserts membership of the family and
the clause may deny it ("had not been a member of any political party" → "a political organisation or view").

Truthful gate.  With a ``gate`` (premise = the original sentence, hypothesis = the rendered one), a node whose
phrase is not entailed is replaced by its parent, and so on up to ⊤.  ⊤ is gated too: its phrase ("a health
matter") still asserts the family, and when even that is not entailed the entity is released as
``ROOT_MARK``, which asserts nothing.  Then every sentence is checked with all of its target edits applied,
and a sentence that fails backs off its finest entity by one step until a fixed point (2026-11-16; before
that the root was exempt and each mention was gated alone, and an independent judge found half of the
release false).  ``RenderLog.gate_first_try`` is the share that passed pass 1 at the first attempt, a utility
figure (E0 row 5); ``gate_marked`` and ``gate_joint_backoffs`` count what the stricter gate took back.
Without a gate nothing is checked and those fields stay empty.

Families that are not targets keep the base lister's replacement, identical in every compared condition.

    from rtg.text.render import Target, render_document
    out = render_document(doc, text, {"HEALTH": Target(...)}, omega=0)
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from ..lattice import Lattice
from ..lattices_text import entry_value

_QUANT = "any|some|no|each|every|all|both|another"      # a span may carry one in place of an article
_DET = re.compile(rf"^(the|a|an|his|her|their|its|this|that|these|those|{_QUANT})\s+", re.I)
# which of them a phrase keeps in place of its own article, singular and plural
_KEEP_SING = ("the", "his", "her", "their", "its", "this", "that", "any", "some", "no", "each",
              "every", "another")
_KEEP_PLUR = ("the", "his", "her", "their", "its", "these", "those", "any", "some", "no", "all", "both")
_ART = re.compile(r"^(a|an)\s+", re.I)
_SENT_END = re.compile(r"[.!?]\s*$")
# "children", "people" and the like are plural without a trailing s; "-ss" and "-us" are not plurals
_PLURAL_NOT_S = ("people", "children", "men", "women", "police", "clergy")
_SINGULAR_S = ("series", "status", "analysis", "campus", "virus")


@dataclass
class Target:
    """A target family: its lattice, a phrase per node, and the solved mechanism."""

    family: str
    lattice: Lattice
    render: Dict[str, str]
    q: Dict[str, Dict[str, float]]


@dataclass
class Edit:
    """One applied span edit."""

    start: int
    end: int
    family: str
    value: Optional[str]
    node: str
    surface: str
    original: str
    gate_tries: int = 0
    first_node: str = ""        # the node handed to the gate, i.e. after the lift and the floor
    drawn: str = ""             # the node ``sample_node`` actually drew, before the lift and the floor
    why: str = ""               # why the span was redacted instead of generalised, when it was
    entry: str = ""             # set when the value is not in the lattice and the item entered above it


@dataclass
class RenderLog:
    doc_id: str
    text: str
    edits: List[Edit] = field(default_factory=list)
    skipped_overlap: int = 0
    oov: int = 0
    no_value: int = 0           # of ``oov``: the normaliser assigned no value at all, only a family
    entered_above: int = 0      # value not in the lattice, entered at an ancestor instead of ⊤
    redacted: int = 0           # target spans that are not noun phrases, so tagged instead of generalised
    gate_first_try: Optional[float] = None
    gate_backoffs: int = 0
    gate_marked: int = 0        # mentions released as ROOT_MARK: even the root's phrase was not entailed
    gate_joint_backoffs: int = 0   # back-offs forced by a sentence that failed only with all its edits in

    @property
    def n_target_edits(self) -> int:
        return sum(1 for e in self.edits if e.value is not None or e.family != "BASE")


# ------------------------------------------------------------------------------------ common random numbers
def crn_u(doc_id: str, family: str, value: str, omega: int) -> float:
    """u ∈ [0, 1) from a stable hash: the same span draws the same u for every ρ and λ."""
    key = f"{doc_id}\x1f{family}\x1f{value}\x1f{omega}".encode("utf-8")
    return int.from_bytes(hashlib.blake2b(key, digest_size=8).digest(), "big") / 2.0 ** 64


def node_order(lattice: Lattice, nodes: Sequence[str]) -> List[str]:
    """Canonical order of a support: by cost, then by name.  See the module docstring on why."""
    return sorted(nodes, key=lambda r: (lattice.cost.get(r, 0.0), r))


def coarser(lattice: Lattice, a: str, b: str) -> str:
    """Whichever of ``a``, ``b`` sits higher in the lattice — the join when one is an ancestor of the other.

    Used for the Λ floor (§4.5): the node released at a lower λ is a bound the higher λ may not go below.
    The two are on one ancestor chain whenever ``b`` came from a back-off or a lift of ``a``, which is the
    only way this is called; the level comparison is the safe fallback for anything else.
    """
    if a == b:
        return a
    if b in lattice.ancestors(a, inclusive=False):
        return b
    if a in lattice.ancestors(b, inclusive=False):
        return a
    return a if lattice.level(a) >= lattice.level(b) else b


def sample_node(lattice: Lattice, row: Dict[str, float], u: float) -> str:
    """Inverse-CDF draw from q*(·|v) over ``node_order``."""
    nodes = node_order(lattice, [r for r, p in row.items() if p > 0])
    if not nodes:
        return lattice.top
    total = sum(row[r] for r in nodes)
    acc = 0.0
    for r in nodes:
        acc += row[r] / total
        if u < acc:
            return r
    return nodes[-1]


# -------------------------------------------------------------------------------------------- grammar rules
_PREP = re.compile(r"\s+(?:to|of|in|on|at|for|with|from|involving|due|concerning|against|under|by)\s+", re.I)


def looks_plural(s: str) -> bool:
    """Is the span's head noun plural?  The head is the last word before the first preposition — the last
    word of the whole span is the wrong test: "the Convention for … Fundamental Freedoms" is singular."""
    core = _PREP.split(re.sub(r"[^\w\s].*$", "", s.strip()), maxsplit=1)[0]
    head = core.split()
    if not head:
        return False
    w = head[-1].lower()
    if w in _PLURAL_NOT_S:
        return True
    if w in _SINGULAR_S or w.endswith(("ss", "us", "is")):
        return False
    return w.endswith("s")


def pluralise(phrase: str) -> str:
    """Plural of a phrase's head noun, with the article dropped: "an injury to the head" → "injuries to the
    head".  The head is the last word before a preposition, or the last word."""
    bare = _ART.sub("", phrase)
    m = re.match(r"^(.*?)(\s+(?:to|of|in|involving|for|with|due)\b.*)$", bare)
    head, tail = (m.group(1), m.group(2)) if m else (bare, "")
    words = head.split()
    if not words:
        return phrase
    w = words[-1]
    if w.endswith("y") and len(w) > 1 and w[-2] not in "aeiou":
        w = w[:-1] + "ies"
    elif w.endswith(("s", "sh", "ch", "x", "z")):
        w += "es"
    elif not w.endswith("s"):
        w += "s"
    return " ".join(words[:-1] + [w]) + tail


def at_sentence_start(text: str, start: int) -> bool:
    before = text[:start].rstrip()
    return before == "" or bool(_SENT_END.search(before + " ")) or before.endswith(("”", '"', ":", ";"))


def fit(phrase: str, span: str, text: str = "", start: int = 0, lead_det: bool = False) -> str:
    """The node's phrase in the span's grammatical form (§4.4).

    Only a phrase that carries an indefinite article is a common noun, so only that kind takes the span's
    determiner or a plural: "Kurdish", "Turkey" and "viral hepatitis" are left alone, which is why the rule
    is the article and not the family.

    ``lead_det`` says a determiner stands immediately before the edit but outside it — the base lister owns
    it, having rewritten "his" to "their" to suppress sex, so ``extend_determiner`` may not take it.  The
    phrase then drops its own article and adds nothing: "their" + "an occupation" would read "their an
    occupation" (44 of these survived the first fix), and re-emitting the determiner would double it.
    """
    out = phrase
    det = _DET.match(span)
    d = det.group(1).lower() if det else None
    possessive = span.strip().endswith(("'s", "\u2019s"))
    if _ART.match(out):
        if looks_plural(span) and not possessive:
            out = pluralise(out)
            if d in _KEEP_PLUR:
                out = f"{d} {out}"
        elif d in _KEEP_SING:
            out = f"{d} {_ART.sub('', out)}"
        elif lead_det:
            out = _ART.sub("", out)          # the determiner is already there, just outside the edit
        else:
            out = _fix_article(out)
    # without the text there is no way to tell the start of a sentence from the default argument
    if text and at_sentence_start(text, start) and span[:1].isupper():
        out = out[:1].upper() + out[1:]
    return out


def _fix_article(phrase: str) -> str:
    """"a injury" → "an injury"; leaves anything without an indefinite article alone."""
    m = _ART.match(phrase)
    if not m:
        return phrase
    rest = phrase[m.end():]
    return ("an " if rest[:1].lower() in "aeiou" else "a ") + rest


_DET_BEFORE = re.compile(rf"(?:^|\W)(the|a|an|his|her|their|its|this|that|these|those|{_QUANT})\s+$",
                         re.I)


_HEAD_AFTER = re.compile(r"^\s+(?:nationals?|citizens?|subjects?)\b", re.I)


def extend_head(text: str, a: int, b: int, ceiling: Optional[int] = None) -> int:
    """The end of the edit, pushed over a head noun the span left behind.

    The lister often lists only the adjective ("Turkish" in "a Turkish national").  Rewriting the adjective
    alone gives "a a national of Turkey national"; the edit has to own the whole noun phrase.
    """
    m = _HEAD_AFTER.match(text[b:b + 12])
    if not m:
        return b
    end = b + m.end()
    return end if ceiling is None or end <= ceiling else b


def extend_determiner(text: str, a: int, b: int, floor: int = 0) -> int:
    """The start of the edit, pulled back over a determiner the span left behind.

    A lister span often begins after the article ("the" + "President of the Second Section"), and the node's
    phrase carries its own, so the replacement would read "the an occupation" — 83 times in 60 build
    documents on 2026-10-30.  An edit has to own the determiner it rewrites.
    """
    if _DET.match(text[a:b]):
        return a
    lo = max(floor, a - 12)
    m = _DET_BEFORE.search(text[lo:a])
    return lo + m.start(1) if m else a


_DATE_PREP = re.compile(r"^(on|in|at)\s+", re.I)
_PREP_BEFORE = re.compile(r"(?:^|\W)(on|in|at)\s+$", re.I)


def extend_preposition(text: str, a: int, b: int, floor: int = 0) -> int:
    """The start of a date edit, pulled back over the preposition that governs it.

    "on" governs a day and "in" a month or anything wider, so generalising "on 16 January 2001" up to the
    month has to rewrite the preposition as well — and an edit can only rewrite what it owns.  Without this
    the build read "on August 2004" 5 625 times (2026-10-30).
    """
    if _DATE_PREP.match(text[a:b]):
        return a
    lo = max(floor, a - 6)
    m = _PREP_BEFORE.search(text[lo:a])
    return lo + m.start(1) if m else a


# --------------------------------------------------------------------------------------------- the sentence
def sentence_bounds(text: str, start: int, end: int) -> Tuple[int, int]:
    """The sentence holding [start, end), for the NLI premise."""
    a = max((text.rfind(c, 0, start) for c in ".!?"), default=-1)
    b = min((p for p in (text.find(c, end) for c in ".!?") if p != -1), default=len(text) - 1)
    return (a + 1 if a >= 0 else 0), min(b + 1, len(text))


# ----------------------------------------------------------------------------------------- family template
# A node's phrase names the value; the span names the person.  For most families the two coincide ("a lawyer"
# → "a legal, social or cultural professional"), but a NATIONALITY node is a country and an ETHNIC node is an
# adjective, so dropping the phrase in would say the person is a country.  §4.4 fits that with a per-family
# template; anything these rules cannot inflect goes to ``phrase_fallback``.
_PERSON_MARK = re.compile(r"\b(?:nationals?|citizens?|nationality|subjects?)\b", re.I)
_ORIGIN_MARK = re.compile(r"\b(?:origin|descent|ethnicity|people|population|minority|"
                          r"kurds?|roma|chechens?|basques?|alevis?|uzbeks?)\b", re.I)


def _nationality(node: str, phrase: str, span: str = "") -> str:
    """A NATIONALITY span comes in three shapes (build 2026-10-30: 448 / 265 / 417 mentions).

    "a Polish national" names a person, so the node becomes "a national of Poland".  "the Republic of
    Poland" names the state itself — the respondent in an ECHR application — and the person form there
    reads "an application against the national of a country in Western Europe", which the NLI gate duly
    threw out.  A bare "Polish" is an adjective; ``extend_head`` pulls the head noun in so it lands in the
    first shape.
    """
    if not _PERSON_MARK.search(span):
        return phrase                                   # the state, not a person: the node speaks for itself
    kind = node.split(":")[0]
    if kind == "country":
        return f"a national of {phrase}"
    if kind in ("sub", "region"):
        return f"a national of a country in {phrase}"
    return "a national of some country"


def _ethnic(node: str, phrase: str, span: str = "") -> str:
    from .art9_values import ETHNIC_TOP, MAJORITY, MINORITY

    if not _ORIGIN_MARK.search(span):
        return phrase                                   # an adjective: no room for "of … origin"
    if node == ETHNIC_TOP:
        return "of some ethnic or national origin"
    if node == MINORITY:
        return "of a minority ethnic origin"
    if node == MAJORITY:
        return "of the majority ethnic origin"
    return f"of {phrase} origin"


_DAY_FIRST = re.compile(r"^\d{1,2}\s")
_MONTH_OR_YEAR = re.compile(r"\b(?:January|February|March|April|May|June|July|August|September|October|"
                            r"November|December|\d{4}s?)\b")


def _date(node: str, phrase: str, span: str = "") -> str:
    """Re-emit the preposition the span's date carried, agreeing with what the node now names: "on" for a
    day, "in" for a month or wider.  ⊤ ("a date") names neither, so it keeps whatever the span had —
    "on a date" reads, "in a date" does not."""
    m = _DATE_PREP.match(span)
    if not m:
        return phrase
    prep = m.group(1).lower()
    if _DAY_FIRST.match(phrase):
        prep = "on"
    elif _MONTH_OR_YEAR.search(phrase):
        prep = "in"
    return f"{prep} {phrase}"


FAMILY_DATE = ("DATETIME", "BIRTH_DECADE")      # families whose phrase is a date, so a preposition agrees
FAMILY_TEMPLATE: Dict[str, Callable[[str, str, str], str]] = {
    "NATIONALITY": _nationality,
    "CITIZENSHIP": _nationality,
    "ETHNIC": _ethnic,
    "DATETIME": _date,
}


def phrase_for(family: str, node: str, render: Dict[str, str], span: str = "") -> str:
    """The phrase of a node as it will stand in the text, before ``fit`` inflects it."""
    tmpl = FAMILY_TEMPLATE.get(family)
    return tmpl(node, render[node], span) if tmpl else render[node]


# ------------------------------------------------------------------------------------------------ rendering
def _apply(text: str, edits: Sequence[Edit]) -> str:
    out = []
    pos = 0
    for e in sorted(edits, key=lambda x: x.start):
        out.append(text[pos:e.start])
        out.append(e.surface)
        pos = e.end
    out.append(text[pos:])
    return "".join(out)


# A span that is only an article carries no value, and rewriting it blocks the next edit from taking that
# article in, which is how "the an occupation" survived the fix above (build 2026-10-30, 001-58496).  A span
# that is only a possessive pronoun is dropped for a target family but kept for the base one, where the
# lister rewrites pronouns on purpose to suppress sex.
REDACTED = "(redacted)"      # the node of an edit that was tagged instead of generalised
# What the root releases when even its phrase is not entailed.  The root's phrase is not empty: "a health
# matter", "the place", "an occupation" each assert that the span belongs to the family, and that is false
# whenever the lister typed the span wrongly ("the extra costs" as HEALTH) or the span is not a whole noun
# phrase ("15 November 2000" with only "2000" in the span gives "15 November a date").  An independent judge
# found half of the gated release false on 2026-11-16 for exactly these reasons, because the root was
# exempt from the gate.  The mark asserts nothing, not even the family.
ROOT_MARK = "[...]"
ARTICLE_ONLY = {"the", "a", "an", "this", "that", "these", "those"}
PRONOUN_ONLY = {"his", "her", "their", "its"}

# The lister's extent is sometimes a clause rather than the noun phrase that mentions the value, and the
# longest-span rule then prefers it: in 001-142636 "had not been a member of any political party at the
# material time" beat the "a political party" inside it.  Substituting a phrase into a clause slot breaks
# the sentence, and — that item carrying no value — ⊤ went on to assert the affiliation the clause denies.
# So the extent is trimmed towards the noun phrase, a noun phrase outranks a longer clause, and a clause
# that survives both is redacted rather than generalised.  The gate cannot stand in for any of this: on the
# 2026-10-30 build it passed clause spans at 0.810, above the 0.771 it gave noun phrases, because once the
# span is a whole clause the hypothesis is a bare noun phrase, which NLI entails from anything on topic.
# Only unambiguous finite forms: a participle is at home inside a noun phrase ("the decision taken by the
# court"), so testing for one would redact spans that substitute perfectly well.  Lower case only, and that
# is not a detail: "May", "Do", "Can" and "Will" are a month and three names, and a case-insensitive test
# redacted 381 dates on the first try, every one of them a May.  A clause inside a sentence carries a
# lower-case auxiliary; a capitalised one would open the sentence, which no span of ours does.  "am" is left
# out altogether, for "9 am".
_FINITE = re.compile(r"\b(?:was|were|is|are|had|has|have|been|do|does|did|will|would|shall|should|"
                     r"may|might|can|could|must|lives|lived|died)\b")
# "no. 36650/05", "Art. 6" and "para. 12" end no sentence, and this corpus is full of them
_ABBREV = {"no", "nos", "mr", "mrs", "ms", "dr", "prof", "art", "arts", "para", "paras", "pp", "p",
           "v", "vs", "cf", "al", "ibid", "st", "ltd", "inc", "e.g", "i.e"}
_STOP_MARK = re.compile(r"[.!?](?:\s+|$)")
_LAST_WORD = re.compile(r"([A-Za-z.]+)$")
# A participle introducing the mention: "born in 1977" → "1977", so the text keeps "born in" to carry it.
# A bare preposition is NOT trimmed — ``extend_preposition`` makes the edit own it, which is the only way
# it can be made to agree with a date that has been generalised.
_LEAD = re.compile(r"^(?:born|dated|lodged|delivered|adopted|filed|issued)\s+(?:on|in|at)\s+", re.I)


def sentence_break(s: str) -> Optional[int]:
    """Where the first real sentence end sits in ``s``, or None."""
    for m in _STOP_MARK.finditer(s):
        if m.group(0)[0] == ".":
            w = _LAST_WORD.search(s[:m.start()])
            if w and w.group(1).lower().strip(".") in _ABBREV:
                continue
        return m.start()
    return None


def np_shape(span: str) -> Optional[str]:
    """Why ``span`` is not a noun phrase, or None when it is one.  A span that merely ends in a full stop is
    one: ``trim_span`` drops that stop, and the test is run on the trimmed extent."""
    s = span.strip()
    cut = sentence_break(s)
    if cut is not None and cut < len(s.rstrip(".!?")):
        return "crosses a sentence"
    if _FINITE.search(s):
        return "has a finite verb"
    return None


def trim_span(text: str, a: int, b: int) -> Tuple[int, int]:
    """Shrink a span towards the noun phrase inside it: drop whatever follows the first sentence end, and a
    leading preposition.  It only ever shrinks, so the value the span mentions cannot change — "on
    12 October 2005" becomes "12 October 2005", and the "on" is left standing in the text to carry it."""
    cut = sentence_break(text[a:b])
    if cut is not None:
        b = a + cut
    m = _LEAD.match(text[a:b])
    if m and a + m.end() < b:
        a += m.end()
    return a, b


def redaction(it: Dict, family: str) -> str:
    """The tag for a span that cannot be generalised: the lister's own bracket where it offers one, else the
    family.  A tag removes the value and asserts nothing, where ⊤ would assert membership of the family."""
    repl = it.get("replacements") or {}
    tags = [r for r in repl if r.startswith("[") and r.endswith("]")]
    return max(sorted(tags), key=lambda r: repl[r]) if tags else f"[{family}]"


def choose_spans(items: Sequence[Dict], targets: Sequence[str] = (),
                 text: str = "") -> List[Tuple[Dict, Tuple[int, int]]]:
    """One edit per character: for a target family a noun phrase wins first, then a span that carries a
    value, then the longest span, then the most confident, then the leftmost.  Shape outranks length because
    the longest extent is sometimes a clause holding the right noun phrase; given ``text`` the extents are
    trimmed towards it first.  Only target families are judged and trimmed — the base lister's replacements
    are written for its own extents.

    A valued target span outranks a *longer* span that carries no value (2026-11-10).  Length alone used to
    decide, so a low-confidence base extent could swallow the noun phrase beside it — and because the base
    extent only enters at a low τ, which span won changed along Λ: the entity lost a mention at the higher
    λ, the entity-level gate no longer had that sentence to satisfy, and the released node came out *finer*
    than at the lower λ.  That broke the nesting Λ exists to provide (0.29% of entity pairs on r1-build),
    so a span the certificate has to account for is no longer outbid by one it does not."""
    tset = set(targets)
    items = [it for it in items if (w := it["expr"].strip().lower()) not in ARTICLE_ONLY
             and not (w in PRONOUN_ONLY and it.get("family") in tset)]
    flat = []
    for it in items:
        target = it.get("family") in tset
        for a, b in it.get("spans", []):
            a, b = int(a), int(b)
            if text and target:
                a, b = trim_span(text, a, b)
            if b > a:
                flat.append((it, (a, b), bool(target)))

    def key(p):
        it, (a, b), target = p
        bad = target and np_shape(text[a:b] if text else it["expr"]) is not None
        claim = bool(target and it.get("value")) and not bad
        return (bad, not claim, -(b - a), -float(it.get("conf", 0.0)), a)

    flat.sort(key=key)
    flat = [(it, sp) for it, sp, _t in flat]
    taken: List[Tuple[int, int]] = []
    out = []
    for it, (a, b) in flat:
        if any(a < y and x < b for x, y in taken):
            continue
        taken.append((a, b))
        out.append((it, (a, b)))
    return sorted(out, key=lambda p: p[1][0])


def _surface(fam: str, node: str, tgt: "Target", original: str, text: str, a: int, lead: bool,
             phrase_fallback) -> str:
    phrase = phrase_for(fam, node, tgt.render, original)
    surface = fit(phrase, original, text, a, lead)
    if phrase_fallback is not None and surface == phrase and _needs_inflection(original, phrase):
        surface = phrase_fallback(original, node, phrase)
    return surface


def render_document(
    doc: Dict,
    text: str,
    targets: Dict[str, Target],
    omega: int = 0,
    gate: Optional[Callable[[str, str], bool]] = None,
    phrase_fallback: Optional[Callable[[str, str, str], str]] = None,
    gate_unit: str = "entity",
    lift: Optional[Callable[[str, str, str], str]] = None,
    node_floor: Optional[Callable[[str, str, str], Optional[str]]] = None,
    root_as_mark: bool = True,
) -> RenderLog:
    """Rewrite one document: target families by q*, the rest by the lister's own replacement.

    The gate decides **once per entity** — one (family, value) of the document, the unit common random
    numbers draw r for — and a node is kept only if it is entailed in *every* sentence the entity occurs
    in; otherwise all of its mentions back off together (decided 2026-10-30).  Judged mention by mention,
    one entity was released at different nodes in different sentences, which a certificate about one
    released node cannot describe.  Measured on build: an inverter reading every mention gains at most
    0.008 over the finest node under this gate.  It does not hide how *often* an entity is mentioned: an
    attacker who links the mentions reads that from the text with or without the gate (ORG held-out, the
    node alone → the node and the count: 0.33 → 0.44 with no gate, 0.36 → 0.46 with this one).
    ``gate_unit="mention"`` keeps the old behaviour for comparison.

    The root is released as ROOT_MARK outright, not as the family's phrase ("a date", "the organisation"),
    whether it was drawn or reached by backing off (decided 2026-11-16).  The root releases nothing, and a
    typed phrase says more than nothing: "In a date the organisation ..." passed the NLI gate and read as
    false.  On 15 held-out documents at lambda8 an independent judge (gpt-4.1, experiments/gate_fix_check.py)
    called 83.3% of changed sentences true with the phrase and 90.6% with the mark; mentions released below
    the root were unchanged (16.5%).  ``root_as_mark=False`` keeps the phrase for comparison.
    """
    log = RenderLog(doc_id=doc["doc_id"], text=text)
    chosen = choose_spans(doc["items"], list(targets), text)
    log.skipped_overlap = sum(len(it.get("spans", [])) for it in doc["items"]) - len(chosen)
    pending = []            # target mentions whose node waits for their entity's gate decision
    prev_end = 0
    for k, (it, (a, b)) in enumerate(chosen):
        fam = it.get("family")
        tgt = targets.get(fam)
        if tgt is not None:
            b = extend_head(text, a, b, ceiling=chosen[k + 1][1][0] if k + 1 < len(chosen) else None)
        a0 = a
        if tgt is not None and fam in FAMILY_DATE:
            a = extend_preposition(text, a, b, floor=prev_end)
        if a == a0:                          # no preposition taken, so a determiner may still be there
            a = extend_determiner(text, a, b, floor=prev_end)
        # a determiner the edit could not take, because the previous edit owns it ("his" → "their")
        lead = a == a0 and not _DET.match(text[a:b]) and _DET_BEFORE.search(text[max(0, a - 12):a])
        prev_end = b
        original = text[a:b]
        if tgt is None:                                  # not a target family: the lister's replacement
            repl = it.get("replacements") or {}
            if not repl:
                continue
            surface = max(sorted(repl), key=lambda k: repl[k])
            log.edits.append(Edit(a, b, fam or "BASE", it.get("value"), "(lister)",
                                  fit(surface, original, text, a, bool(lead)), original))
            continue
        value = it.get("value")
        why = np_shape(original)
        if why is not None:          # a clause, not a noun phrase: tag it, because ⊤ would still assert
            log.redacted += 1
            log.edits.append(Edit(a, b, fam, value, REDACTED, redaction(it, fam), original, why=why))
            continue
        # A value the frozen lattice never saw enters at the finest ancestor that has a q row, rather than
        # going to ⊤; ``rtg.lattices_text.entry_value`` holds the rule and what it does to the certificate.
        entry = entry_value(fam, value, it, tgt.q)
        if entry is None:
            log.oov += 1
            log.no_value += value is None
            node, drawn, key = tgt.lattice.top, tgt.lattice.top, ("oov", len(log.edits))
        else:
            log.entered_above += entry != value
            # ``value``, not ``entry``, keys the common random numbers and the gate: the entity is the
            # original value, so two unseen days of one month stay two entities with their own draw, and
            # the gate still decides once per entity.  Only the lattice-facing calls take ``entry``, which
            # is the node the mechanism actually has a solved row for.
            node = sample_node(tgt.lattice, tgt.q[entry], crn_u(doc["doc_id"], fam, value, omega))
            drawn = node
            if lift is not None:
                # λ7…λ9 of §4.5 are λ6 with r raised to an ancestor, and the raise has to happen *after* the
                # draw: folding it into q would change the inverse-CDF, so the same u would pick a different
                # node and the Λ path would stop being nested, which is the one property it must have
                node = lift(fam, entry, node)
            if node_floor is not None:
                # §4.5: the node released at a lower λ is a floor here, so Λ is nested *by construction*.
                # The draw alone is already nested (crn_u does not key on λ) but the gate's back-off is
                # not: it decides per entity over the entity's mentions, and the τ filter changes which
                # mentions the entity has, so a sentence that forced a back-off at a lower λ can be absent
                # at a higher one and the node come out finer.  Carrying the floor forward removes that
                # without touching q: the gate may still coarsen further, never refine.
                fl = node_floor(doc["doc_id"], fam, entry)
                if fl is not None and fl in tgt.lattice.nodes:
                    node = coarser(tgt.lattice, node, fl)
            key = (fam, value) if gate_unit == "entity" else ("mention", len(log.edits))
        log.edits.append(None)                          # filled in once the entity's node is decided
        pending.append((len(log.edits) - 1, key, fam, value, node, a, b, original, bool(lead), drawn,
                        entry if entry and entry != value else ""))

    groups: Dict = {}
    for m in pending:
        groups.setdefault(m[1], []).append(m)

    def surfaces_of(st):
        """Each mention's surface for an entity's current state."""
        if st["mark"]:
            return [ROOT_MARK for _ in st["ms"]]
        tgt = targets[st["fam"]]
        return [_surface(st["fam"], st["node"], tgt, orig, text, a, lead, phrase_fallback)
                for _i, _k, _f, _v, _n, a, _b, orig, lead, _d, _e in st["ms"]]

    def back_off(st):
        """One step coarser: the parent, and from the root the mark, which is final."""
        tgt = targets[st["fam"]]
        if st["node"] == tgt.lattice.top:
            st["mark"], st["why"] = True, "root not entailed"
        else:
            st["node"] = tgt.lattice.parent.get(st["node"]) or tgt.lattice.top
            if root_as_mark and st["node"] == tgt.lattice.top:
                st["mark"], st["why"] = True, "root released as the mark"

    # Pass 1, per entity: a node is kept only if every one of its mentions is entailed on its own.  The root
    # is checked like any other node (it used to be exempt, "entailed by construction"); when it fails too,
    # the entity is released as ROOT_MARK.
    first_try = [0, 0]
    state: Dict = {}
    for key, ms in groups.items():
        _i, _k, fam, _value, node, *_rest = ms[0]
        st = {"ms": ms, "fam": fam, "node": node, "mark": False, "tries": 0, "first_node": node, "why": ""}
        if root_as_mark and node == targets[fam].lattice.top:
            st["mark"], st["why"] = True, "root released as the mark"
        while True:
            st["tries"] += 1
            if gate is None or st["mark"]:
                break
            ok = True
            for (_i, _k, _f, _v, _n, a, b, _o, _l, _d, _e), surface in zip(ms, surfaces_of(st)):
                s0, s1 = sentence_bounds(text, a, b)
                premise = text[s0:s1]
                if not gate(premise, premise[:a - s0] + surface + premise[b - s0:]):
                    ok = False
                    break
            if ok:
                break
            log.gate_backoffs += len(ms)
            back_off(st)
            if st["mark"]:
                break
        state[key] = st
        first_try[0] += (st["tries"] == 1) * len(ms)
        first_try[1] += len(ms)

    # Pass 2, per sentence: each edit entailed on its own does not make the sentence true once all of them
    # are in it ("the organisation ... under the supervision of the organisation and the organisation
    # reported to the organisation"), and coarsening is not monotone in context either, so every sentence
    # is checked with all of its target edits applied.  A failing sentence backs off its finest entity by
    # one step; this repeats to a fixed point, which exists because nodes only coarsen and the mark is
    # final.  Backing an entity off coarsens it in every sentence it occurs in, so it stays one node.
    if gate is not None and state:
        by_sent: Dict = {}
        for key, st in state.items():
            for pos, m in enumerate(st["ms"]):
                by_sent.setdefault(sentence_bounds(text, m[5], m[6]), []).append((key, pos))
        for _round in range(256):
            moved = False
            for (s0, s1), members in sorted(by_sent.items()):
                premise = text[s0:s1]
                hyp = premise
                for key, pos in sorted(members, key=lambda kp: -state[kp[0]]["ms"][kp[1]][5]):
                    st = state[key]
                    m = st["ms"][pos]
                    hyp = hyp[:m[5] - s0] + surfaces_of(st)[pos] + hyp[m[6] - s0:]
                if gate(premise, hyp):
                    continue
                cands = [k for k, _p in members if not state[k]["mark"]]
                if not cands:
                    continue                 # every edit here is already the mark: nothing left to take back
                k = min(cands, key=lambda k: (targets[state[k]["fam"]].lattice.level(state[k]["node"]),
                                              min(state[k]["ms"][p][5] for kk, p in members if kk == k)))
                back_off(state[k])
                if state[k]["mark"]:
                    state[k]["why"] = "root not entailed with the sentence's other edits"
                log.gate_joint_backoffs += 1
                moved = True
            if not moved:
                break

    for key, st in state.items():
        top = targets[st["fam"]].lattice.top
        log.gate_marked += len(st["ms"]) if st["mark"] else 0
        for m, surface in zip(st["ms"], surfaces_of(st)):
            idx, _k, fam, value, _n, a, b, orig, _l, drawn, entry = m
            # the mark releases the root: the mechanism, the channel and the certificate all see the root
            log.edits[idx] = Edit(a, b, fam, value, top if st["mark"] else st["node"], surface, orig,
                                  gate_tries=st["tries"], first_node=st["first_node"], drawn=drawn,
                                  why=st["why"], entry=entry)
    if gate is not None and first_try[1]:
        log.gate_first_try = first_try[0] / first_try[1]
    return log


def _needs_inflection(span: str, phrase: str) -> bool:
    """Is this a span ``fit`` cannot put in the right form?

    One case only: the span is plural and the phrase is a proper or mass noun, so ``pluralise`` has nothing
    to work with ("the Kurds" + "Kurdish").  A phrase with an indefinite article the rule can always inflect,
    and a determiner in the span is no trouble by itself — dropping it is right in front of a proper noun
    ("the Republic of Turkey" → "Turkey") and so is keeping none ("1993" → "the 1990s").
    """
    return not _ART.match(phrase) and looks_plural(span) and not looks_plural(phrase) != bool(_DET.match(phrase))


def rendered_text(log: RenderLog) -> str:
    return _apply(log.text, log.edits)
