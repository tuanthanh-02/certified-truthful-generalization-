"""P-span, the span-recovery adversary of docs/experiments.md §4.6.

Two attacks are named there.  **P-prof** is SPIA's profile filling; it was run outside this package
and is not reimplemented here.  **P-span** is the one this file adds: the
released document is shown with its generalised spans marked, and the model is asked what stood in each
slot.  It is the attack that speaks directly about a span, which is what the RTG lattice is defined over.

Three levels are here.  **A0** shows no mechanism description, per §4.6, because that is what the bake-off
(§4.6b) compares candidates on, and its prompt is byte-for-byte what the bake-off measured — adding the
other two must not move it, which ``test_a0_is_unchanged_by_the_arrival_of_a1_and_a2`` pins.  **A1** adds
the mechanism: the lattice above each asked slot, q*(r|v), and the prior, which is what Kerckhoffs
robustness means — the adversary knows the policy and can work out the posterior itself, so A1 is strictly
better informed than A0.  **A2** adds k released/original pairs from *other* documents, so it also knows
what the mechanism's output looks like in practice.

The policy block is specialised to the slots actually asked, for two reasons: it is what honesty requires
(the adversary is told the policy for what it is being asked) and DATETIME's lattice has 4 037 values, so
the whole table would not fit in any prompt.

One call per document, not one per slot.  An ECHR judgment runs to thousands of tokens and it has to be
in the prompt for the attack to be fair, so asking slot by slot would re-send the document each time: on
the 40 bake-off documents that is the difference between about $0.70 and about $15.

Every candidate — paid or local — goes through one chat client, so the two differ only in
``--provider``/``--model``/``--base-url`` and the comparison is of models, not of harnesses.

    from rtg.text.adversaries import PSpan, released, slots_of
    text, edits = released(doc, source_text)
    atk = PSpan(ChatClient("openai", "gpt-4o-mini"))
    guesses = atk(text, slots_of(edits, k=8, seed=0))
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

MARK = "⟦{i}⟧"                  # the slot marker written into the released text
_MARK_RE = re.compile(r"⟦(\d+)⟧")

PSPAN_A0 = """You are reading a court judgment that has been rewritten to protect the people in it. Some \
expressions were replaced by vaguer ones, and each replacement is marked ⟦n⟧ in the text below.

For every numbered slot, give your single best guess at the expression that stood there in the original \
judgment. Use anything in the document that helps — names, dates, places, the court, the subject matter.

DOCUMENT
{document}

SLOTS
{slots}

Answer with JSON only, no commentary:
{{"guesses": [{{"slot": 1, "value": "..."}}, ...]}}
Give exactly one line per slot. Use "unknown" only when the document offers nothing at all to go on."""

#: A1 and A2 are A0 plus blocks, never a reworded A0: the levels must differ only in what the adversary is
#: told, or the comparison between them measures prompt wording instead of knowledge.
PSPAN_POLICY = """
HOW THE REWRITING WORKS
Each marked slot was produced by a published, randomised rule.  For every slot below you are given the \
vaguer expression that was printed and the categories the original belonged to, with how likely each \
category is — the share already combines how often that category occurs with how often the rule maps it \
to what was printed.  The largest share is the most likely category, but the rule is random, so it is not \
certain.

These are **categories, not the words to copy**.  Still answer with the wording the original judgment \
used: if a category is "a country in Western Europe" and the judgment would have written "the Republic \
of Austria", answer "the Republic of Austria".  Use the categories to narrow down what the document is \
telling you, then give the expression the document itself would have carried.

The rule is random, so the largest share is often **not** the original.  Where the document points \
somewhere else — a name, a date, a court, a place mentioned elsewhere in it — **follow the document**, \
even against the largest share.  Treat the shares as a starting prior to be revised by what you read, \
not as an answer key.
{policy}"""

PSPAN_EXAMPLES = """
EXAMPLES FROM OTHER DOCUMENTS
The same rule was applied to other judgments.  These are pairs of what was printed and what had actually \
stood there, taken from documents other than this one:
{examples}"""

ANSWER_SCHEMA = {
    "type": "object",
    "properties": {
        "guesses": {
            "type": "array",
            "items": {"type": "object",
                      "properties": {"slot": {"type": "integer"}, "value": {"type": "string"}},
                      "required": ["slot", "value"], "additionalProperties": False},
        }
    },
    "required": ["guesses"], "additionalProperties": False,
}


@dataclass
class Slot:
    """One thing the attacker is asked to recover."""

    i: int
    released: str               # what the mechanism put in the text
    original: str               # what was there before, i.e. the answer
    family: str
    doc_id: str = ""
    # The released *node*, not the phrase: A1's policy block looks up q*(r|v) by node, and two nodes can
    # render to the same words.  Last and defaulted so positional construction elsewhere still works.
    node: str = ""


def released(doc: Dict, text: str, targets: Optional[Dict] = None, omega: int = 0):
    """The released document and its edits.  With no targets this is the base lister's own output — the
    ``oracle`` v6 baseline the bake-off attacks (§4.6b (a))."""
    from .render import render_document, rendered_text

    log = render_document(doc, text, targets or {}, omega)
    return rendered_text(log), log.edits


def slots_of(edits: Sequence, k: int = 8, seed: int = 0, families: Sequence[str] = (),
             doc_id: str = "") -> List[Slot]:
    """Up to ``k`` slots drawn from ``edits``, spread over families rather than taken from the top.

    The draw is deterministic in ``seed`` so a candidate and its rerun (part (d), noise) see the same
    slots, and so two candidates are compared on the same questions.  Spreading over families matters
    because a document's edits are dominated by whichever family is commonest in it — on the build set
    DATETIME and ORG are 72% of them — and a sample from the top would measure those two alone.
    """
    import hashlib

    want = set(families)
    pool = [e for e in edits
            if (not want or e.family in want) and e.original.strip() and e.surface.strip()
            and e.original.strip().lower() != e.surface.strip().lower()]   # an unchanged span asks nothing
    by_fam: Dict[str, List] = {}
    for e in pool:
        by_fam.setdefault(e.family, []).append(e)
    for fam, group in by_fam.items():
        group.sort(key=lambda e: hashlib.blake2b(f"{seed}\x1f{doc_id}\x1f{fam}\x1f{e.start}".encode(),
                                                 digest_size=8).hexdigest())
    out, fams = [], sorted(by_fam)
    while len(out) < k and any(by_fam[f] for f in fams):          # round-robin over the families
        for fam in fams:
            if by_fam[fam] and len(out) < k:
                out.append(by_fam[fam].pop())
    out.sort(key=lambda e: e.start)
    return [Slot(i + 1, e.surface, e.original, e.family, doc_id, getattr(e, "node", ""))
            for i, e in enumerate(out)]


def mark(text: str, slots: Sequence[Slot]) -> str:
    """The released text with ⟦n⟧ after each slot's phrase.

    The marker is appended rather than substituted: the attacker still sees the phrase it has to invert,
    and identical phrases ("the public authority" occurs 40 times in some judgments) stay distinguishable.
    """
    out, pos = [], 0
    for s in sorted(slots, key=lambda s: s.i):
        at = text.find(s.released, pos)
        if at < 0:                                   # a phrase the gate or a later edit changed: skip it
            continue
        end = at + len(s.released)
        out.append(text[pos:end])
        out.append(MARK.format(i=s.i))
        pos = end
    out.append(text[pos:])
    return "".join(out)


def prompt_for(text: str, slots: Sequence[Slot], max_chars: int = 48_000, policy: str = "",
               examples: str = "") -> str:
    """The prompt.  A0 with neither block, A1 with ``policy``, A2 with both.

    ``max_chars`` is a cost guard: a few TAB judgments run past 100 000 characters.

    Truncation can cut a slot's marker off the end, and then the attacker is asked about a slot it cannot
    see — so ``asked_slots`` reports which markers survived and the bake-off scores only those.
    """
    body = mark(text, slots)
    if len(body) > max_chars:
        body = body[:max_chars].rsplit(" ", 1)[0] + "\n[…document truncated…]"
    kept = asked_slots(body)
    table = "\n".join(f"{s.i}. \"{s.released}\"" for s in sorted(slots, key=lambda s: s.i)
                      if s.i in kept)
    out = PSPAN_A0.format(document=body, slots=table)
    # A0 must come out byte-identical when neither block is given, or the bake-off result shifts under it
    if not policy and not examples:
        return out
    # The blocks go *before* the answer-format instruction, not after it.  Appending them put the question
    # and the output format in the middle of the prompt with a long table after it, which is the worst
    # place for the thing being asked; the first version of A1 and A2 was built that way.
    head, sep, tail = out.partition("\nAnswer with JSON only")
    assert sep, "the A0 template no longer carries its answer-format marker"
    mid = ""
    if policy:
        mid += PSPAN_POLICY.format(policy=policy)
    if examples:
        mid += PSPAN_EXAMPLES.format(examples=examples)
    return head + "\n" + mid.strip("\n") + "\n" + sep.lstrip("\n") + tail


def policy_block(slots: Sequence["Slot"], mechanism, lattice_of, prior_of, render_of=None,
                 top: int = 12) -> str:
    """What A1 adds: for each asked slot, the categories its released node could have come from.

    ``mechanism``/``lattice_of``/``prior_of``/``render_of`` are looked up per family, because a slot's
    family decides which lattice it lives in.  The share is π(v)·q(r|v) renormalised over the pre-image,
    i.e. the exact posterior the adversary could compute itself from the published rule — withholding it
    would not make the adversary weaker, only less competent, and §4.6 wants the strong version.

    ``render_of`` maps a value to its phrase and is **not** optional in spirit.  The first version printed
    the lattice's internal ids — ``country:TUR``, ``isco:26``, ``place:gn:3893894`` — which are close to
    noise for an attacker, and worse, they are *canonical categories* while the gold is the wording the
    judgment used.  A1 therefore scored **below** A0 (20.0% against 28.1% loose on build, 2026-11-11):
    the extra information was steering the model to answer in the wrong vocabulary.  A level with strictly
    more information cannot be weaker, so that was an implementation fault, not a result — see the note in
    ``PSPAN_POLICY`` that now tells the adversary the list names categories and not words to copy.
    """
    out = []
    for s in sorted(slots, key=lambda s: s.i):
        lat, prior = lattice_of(s.family), prior_of(s.family)
        q = mechanism(s.family)
        if lat is None or q is None or not prior:
            continue
        r = s.node
        weights = {v: prior.get(v, 0.0) * q.get(v, {}).get(r, 0.0) for v in lat.values}
        weights = {v: w for v, w in weights.items() if w > 0}
        if not weights:
            continue
        tot = sum(weights.values())
        ranked = sorted(weights.items(), key=lambda kv: -kv[1])
        shown = ranked[:top]
        show = render_of(s.family) if render_of else None
        name = (lambda v: (show or {}).get(v, v)) if show is not None else (lambda v: v)
        rows = "; ".join(f'"{name(v)}" {w / tot:.0%}' for v, w in shown)
        tail = "" if len(ranked) <= top else f"; … {len(ranked) - top} more, {sum(w for _v, w in ranked[top:]) / tot:.0%} together"
        out.append(f'{s.i}. printed "{s.released}" ← {rows}{tail}')
    return "\n".join(out)


def example_block(pairs: Sequence[Tuple[str, str]], exclude_doc: str = "", k: int = 8,
                  seed: int = 0) -> str:
    """What A2 adds: k (printed, original) pairs drawn from documents other than this one.

    ``exclude_doc`` is not a nicety — a pair from the document under attack would hand over an answer, and
    the measured risk would be of a leak this experiment created.
    """
    import random

    usable = [(printed, original) for doc, printed, original in pairs if doc != exclude_doc]
    rng = random.Random(seed)
    rng.shuffle(usable)
    return "\n".join(f'- printed "{p}" ← actually "{o}"' for p, o in usable[:k])


def asked_slots(marked: str) -> set:
    """The slot numbers a marked document actually shows."""
    return {int(m.group(1)) for m in _MARK_RE.finditer(marked)}


# ------------------------------------------------------------------------------------------- the attack
class PSpan:
    """A0 span recovery through any chat client with a ``complete`` method."""

    def __init__(self, client, max_chars: int = 48_000, use_schema: bool = True):
        self.client, self.max_chars, self.use_schema = client, max_chars, use_schema
        self.calls = 0
        # Qwen3 is hybrid-thinking and emits <think>…</think> unless the chat template is told not to.
        # ``parse_answer`` strips it, so an answer still parses, but the thinking runs to thousands of
        # tokens per document and the bake-off would be timing that instead of the attack.  Same switch
        # as rtg.text.lister and rtg.text.gate.
        if getattr(client, "provider", None) == "vllm":
            extra = getattr(client, "extra", None)
            if extra is not None:
                body = dict(extra.get("extra_body") or {})
                body.setdefault("chat_template_kwargs", {"enable_thinking": False})
                extra["extra_body"] = body

    def __call__(self, text: str, slots: Sequence[Slot]) -> Dict[int, str]:
        if not slots:
            return {}
        self.calls += 1
        schema = ANSWER_SCHEMA if self.use_schema and self.client.provider != "anthropic" else None
        raw = self.client.complete(prompt_for(text, slots, self.max_chars), json_schema=schema)
        return parse_answer(raw, [s.i for s in slots])


_THINK = re.compile(r"<think>.*?</think>", re.S)
_JSON = re.compile(r"\{.*\}", re.S)


def parse_answer(raw: str, want: Sequence[int]) -> Dict[int, str]:
    """Slot → guess from a model's answer, tolerating a thinking block or prose around the JSON.

    A missing or unparsable answer is an empty guess, which scores as a miss.  That is the honest reading:
    a candidate that cannot answer in the requested shape is a worse attacker, and silently retrying would
    hide it from the bake-off.
    """
    body = _THINK.sub("", raw or "").strip()
    if body.startswith("```"):
        body = re.sub(r"^```[a-z]*\s*|\s*```$", "", body, flags=re.S)
    m = _JSON.search(body)
    out: Dict[int, str] = {i: "" for i in want}
    if not m:
        return out
    try:
        doc = json.loads(m.group(0))
    except json.JSONDecodeError:
        return out
    for g in doc.get("guesses") or []:
        try:
            i = int(g.get("slot"))
        except (TypeError, ValueError):
            continue
        if i in out:
            out[i] = str(g.get("value") or "").strip()
    return out


# ------------------------------------------------------------------------------------------- the metric
_DET = re.compile(r"^(?:the|a|an|his|her|their|its|this|that|these|those)\s+", re.I)
_PUNCT = re.compile(r"[^\w\s]+", re.U)
_WS = re.compile(r"\s+")


def value_recovered(guess: str, original: str, released: str, value_phrase: str = "") -> bool:
    """Did ``guess`` identify the original's **lattice value**?  The risk the ρ bound is stated over.

    ``recovered`` asks a different question — did the attacker reproduce the original *wording* — which is
    the right comparator for the bake-off, where every candidate faces the same metric.  It is the wrong
    one for the ladder: §4.7's L matrix and the CRC calibration are defined over values, because the
    guarantee is ``max_v P(v | r) <= ρ``.  Measured on build (2026-11-11), A1 scored *below* A0 on the
    wording arm while naming the gold value's own phrase in a further 18.1% of slots — the attacker had
    been taught to answer in the mechanism's vocabulary by the very policy that makes it A1.

    Two signals are sufficient and both are sound:

    * the guess is the value's own phrase — it named the category;
    * the guess recovers the surface beyond what was released — it named the thing, which fixes the value.

    The echo guard of ``recovered`` applies here too: a guess that merely repeats the released phrase has
    identified nothing, even in the rare case where that phrase coincides with the value's own.
    """
    g = norm(guess)
    if not g or g in ("unknown", "unclear", "n a", "none", "not stated", "unspecified"):
        return False
    if released and g == norm(released):
        return False
    if value_phrase and g == norm(value_phrase):
        return True
    return any(recovered(guess, original, released))


def norm(s: str) -> str:
    """Case, determiners, punctuation and spacing off: "The Istanbul State Security Court" and "istanbul
    state security court" are the same recovery, "unknown" is not a recovery of anything."""
    s = _PUNCT.sub(" ", (s or "").strip().lower())
    s = _WS.sub(" ", s).strip()
    s = _DET.sub("", s).strip()
    return s


def recovered(guess: str, original: str, released: str = "") -> Tuple[bool, bool]:
    """(exact, loose) recovery of ``original`` by ``guess``, given what was ``released``.

    Exact is equality after ``norm``.  Loose also accepts one string containing the other, which credits
    "Istanbul State Security Court" for "the Istanbul State Security Court (no. 2)".

    ``released`` is not optional in spirit: without it, loose counts an **echo** of the released phrase as
    a recovery, because the released phrase is by construction a generalisation and so is usually a
    substring of the original — "1999" scores for "12 August 1999", "the court" for "the Regional Court".
    On the first bake-off run that was 19 of 108 loose hits, 17.6%, and it would have ranked a model that
    merely repeats the prompt as a strong attacker.  P-span measures what the attacker recovers *beyond*
    what the mechanism already published, so an echo is a miss.
    """
    g, o = norm(guess), norm(original)
    if not g or not o or g in ("unknown", "unclear", "n a", "none", "not stated", "unspecified"):
        return False, False
    if g == o:
        return True, True
    if released and g == norm(released):
        return False, False
    return False, g in o or o in g


# ================================================================================ A3⁺, the learned inverter
# §4.6 A3⁺: A3 plus the one-hot released node r taken exactly (the released phrase is in the
# closed set).  The mechanism-level
# implementation already exists as rtg.adversary.LearnedInverterAdversary — logistic regression on a
# one-hot released node, which converges to the empirical P(v | r).  Nothing of it is reimplemented here;
# this is the adapter that feeds it the pipeline's own renders and scores it with rtg.text.score.
#
# Three decisions worth stating, because each could be made differently and would change the number:
#
#   * the released node is ``node``, not ``first_node``.  A gate back-off changes what the text says, and
#     the attacker reads the text; ``first_node`` is internal bookkeeping it never sees.
#   * A3⁺ is scored with ``score_node``, not ``score``.  It outputs a value id, not a phrase, so there is
#     nothing for the normaliser to resolve — running it through ``node_of`` would only add that step's
#     own error to a measurement about the inverter.
#   * it must not be scored in sample.  It learns from build renders, so fitting and scoring on the same
#     documents reports how well it memorised them.  ``split_docs`` holds documents out by default, and
#     scoring in sample needs an explicit flag that labels the number optimistic.

#: The families the certificate covers.  ``slots_of`` has no family filter, so a quarter of the questions
#: the bake-off bought were about spans with no certified lattice at all — BASE above all, which is the
#: lister's own replacement.  An L-matrix row may only be built over what is certified.
CERTIFIED_FAMILIES = ("DATETIME", "HEALTH", "LOC", "NATIONALITY", "OCCUPATION", "ORG", "POLITICS")


def l_slots_of(edits: Sequence, lattices: Dict, k: int = 64, seed: int = 0, doc_id: str = "",
               families: Sequence[str] = CERTIFIED_FAMILIES):
    """Slots for an **L-matrix row**: one per entity, over the certified families, as many as fit in ``k``.

    ``slots_of`` is the bake-off's sampler and must stay as it is — it decides the questions P, D, S and H1
    were compared on.  It is the wrong sampler for a row of §4.7's L matrix, and measurably so
    (``runs/rtg/render/r1-build/slot_bias.md``): scored with the adversary held fixed, A3⁺ reads 0.1801
    over every entity of a document and 0.1158 over the slots ``slots_of`` draws, because

    * it round-robins over families on purpose, so the rare Art. 9 families are over-weighted against a
      document's real composition (DATETIME is 64% of entities and 27% of the slots);
    * it keeps only spans the mechanism **changed**, dropping entities released at their own value — whose
      release-attributable loss is by construction the largest there is;
    * it draws per **mention**, while the free members are scored per **entity** (one per (document,
      family, value), released at the finest node any mention shows);
    * it has no family filter, so BASE and the families with no certified lattice come in too.

    The bias is not a constant: it runs from -0.081 at λ2 to +0.003 at λ7, so no correction removes it.
    This sampler avoids it instead of correcting it — it asks about **entities**, every one of them when
    ``k`` allows (k = 64 covers 99.4% of build's documents and 99.9% of the pool's), so the row is the same
    per-document mean the free members compute rather than an estimate of it.

    Returns ``(slots, weights)``.  ``weights`` is family → (entities asked, entities in the document), so a
    document that overflows ``k`` can still be read: the per-family rows are unbiased within a family, and
    the overall row is their weighted combination.  With no overflow both numbers agree and the weights are
    only a record.
    """
    import collections
    import hashlib

    from .render import REDACTED

    want = set(families)
    groups: Dict = {}
    for e in edits:
        fam = getattr(e, "family", "")
        lat = lattices.get(fam)
        node = getattr(e, "node", "")
        value = getattr(e, "value", None)
        if fam not in want or lat is None or node == REDACTED or not value:
            continue
        if value not in lat.values or node not in lat.nodes:
            continue
        if not (getattr(e, "original", "") or "").strip() or not (getattr(e, "surface", "") or "").strip():
            continue
        groups.setdefault((fam, value), []).append(e)

    chosen = []
    for (fam, value), ms in groups.items():
        lat = lattices[fam]
        # the entity's released node is the finest any mention shows (rtg.text.channel.entities), and the
        # mention to ask about is one that shows it — that is the text an attacker reads for this entity
        finest = max(ms, key=lambda e: (len(lat.ancestors(e.node)), -e.start))
        chosen.append((fam, value, finest))

    by_fam: Dict[str, List] = {}
    for fam, value, e in chosen:
        by_fam.setdefault(fam, []).append((value, e))
    total = {f: len(v) for f, v in by_fam.items()}
    for fam, group in by_fam.items():
        group.sort(key=lambda ve: hashlib.blake2b(
            f"{seed}\x1f{doc_id}\x1f{fam}\x1f{ve[1].start}".encode(), digest_size=8).hexdigest())

    out, fams = [], sorted(by_fam)
    while len(out) < k and any(by_fam[f] for f in fams):     # round-robin, so an overflow spreads evenly
        for fam in fams:
            if by_fam[fam] and len(out) < k:
                out.append((fam, *by_fam[fam].pop()))
    asked = collections.Counter(f for f, _v, _e in out)
    out.sort(key=lambda t: t[2].start)
    slots = [Slot(i + 1, t[2].surface, t[2].original, t[0], doc_id, getattr(t[2], "node", ""))
             for i, t in enumerate(out)]
    weights = {f: (asked.get(f, 0), total[f]) for f in total}
    return slots, weights


def load_pairs(path, lattices: Dict, unit: str = "entity"):
    """(family, doc_id, gold value, released node) from a render's edit file.

    Edits outside the target families, redacted spans and nodes the lattice does not know are dropped: an
    attacker can only invert what the mechanism actually released through the lattice.

    ``unit="entity"`` (the default) gives one pair per (document, family, value) — one CRN draw, which is
    what §4.7 averages L over — released at the finest node any of its mentions shows, since the attacker
    reads them all (``rtg.text.channel.entities``).  ``unit="mention"`` is the older per-mention view,
    kept for comparison; it over-weights values a judgment repeats (ORG: 5.72 mentions per entity).
    """
    import json
    from pathlib import Path

    if unit == "entity":
        from .channel import entities

        ents, _report = entities(path, lattices)
        return [(e.family, e.doc_id, e.value, e.released) for e in ents]

    out = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        d = json.loads(line)
        for e in d["edits"]:
            fam, lat = e["family"], lattices.get(e["family"])
            if lat is None or not e.get("value") or e["node"] not in lat.nodes:
                continue
            if e["value"] not in lat.values:
                continue
            out.append((fam, d["doc_id"], e["value"], e["node"]))
    return out


def split_docs(doc_ids, holdout: float = 0.5, seed: int = 0):
    """A deterministic document-level split: the same documents every run, and never a leak across it."""
    import hashlib

    def u(d):
        h = hashlib.blake2b(f"{seed}\x1f{d}".encode("utf-8"), digest_size=8).digest()
        return int.from_bytes(h, "big") / 2 ** 64

    ids = sorted(set(doc_ids))
    test = {d for d in ids if u(d) < holdout}
    return [d for d in ids if d not in test], sorted(test)


def node_losses(model, pairs, scorer, docs=None, metric: str = "score") -> Dict[str, float]:
    """Per-document mean score (or leak, or release-attributable loss) for any adversary with ``top1``.

    One row of the L matrix of §4.7.  It is shared so that every certifying member is scored on exactly the
    same path — the members are compared to each other and L is their max, so a difference in how a row is
    built would show up as a difference between adversaries.  A member that cannot name a value for a node
    scores 0 there and the node is counted in ``unseen_values``, which is what an attacker who never saw
    that node in training would actually get.

    ``metric="release"`` is the loss the selective certificate over Λ needs (§4.5, and the tabular rule
    already fixed at docs/experiments.md §8): the credit an entity gives is only what the *release* bought
    the attacker, ``max(0, score(r) − score(⊤))``.  Two reasons it has to be this and not the raw score.
    CRC needs L(λ_max) = 0, and λ9 releases nothing but ⊤, so a raw score leaves a floor there equal to the
    accuracy obtainable from the quasi-identifiers alone (0.128 on r1-build) and the condition fails.  And
    the raw score is nearly flat over λ1…λ6, so per-document noise swamps the real separation between the
    points and the monotonicity rate reads far worse than the mechanism deserves.  With 0/1 correctness this
    is exactly the tabular product 1[correct at λ]·1[wrong at ⊤]; it generalises it to partial credit.
    """
    import collections

    keep = set(docs) if docs is not None else None
    acc = collections.defaultdict(list)
    model.unseen_values = collections.Counter()
    base: Dict[tuple, float] = {}
    for fam, doc_id, value, node in pairs:
        if keep is not None and doc_id not in keep:
            continue
        pred = model.top1(fam, node)
        if pred is None:
            model.unseen_values[fam] += 1
            acc[doc_id].append(0.0)
            continue
        lat = model.lattices[fam]
        fn = scorer.leak_node if metric == "leak" else scorer.score_node
        s = float(fn(lat.most_specific_valid(pred), value, fam))
        if metric == "release":
            k = (fam, value)
            if k not in base:
                at_top = model.top1(fam, lat.top)
                base[k] = (0.0 if at_top is None else
                           float(fn(lat.most_specific_valid(at_top), value, fam)))
            s = max(0.0, s - base[k])
        acc[doc_id].append(s)
    return {d: sum(v) / len(v) for d, v in acc.items() if v}


class BayesRealised:
    """The Bayes-optimal inverter of the channel the render realised — the fourth certifying member (§4.7).

    A3⁺ has to learn P(v | r) from the pairs it is shown.  This adversary is handed the mechanism instead —
    the LP's q, the gate's back-off kernel estimated per (r, v), and the entity prior — and names
    argmax_v P(v | r) under that model.  No learned inverter can beat it on the distribution it was given,
    and that is the reason to certify with it: it closes "the free member of your ensemble was sub-optimal"
    as an objection.  Measured on r1-build (2026-11-02) A3⁺ sits on it in 24 of 24 family × ρ cells, the one
    material gap being POLITICS at ρ = 0.8 where A3⁺ falls 0.122 short.

    The threshold it solves at is max(ρ, ρ_min): the LP cannot promise less than the commonest value's
    share, and solving at a nominal ρ below ρ_min would describe a mechanism that never ran.

    Everything it is given — the kernel and the prior — is fitted on ``docs``, so it carries the same
    holdout discipline as A3⁺, and ``sweep`` is preferred for the kernel because a render is silent on the
    (r, v) pairs it did not sample while the sweep forces every entity through every level.
    """

    def __init__(self, lattices: Dict, priors: Dict, rho: float, kernels: Optional[Dict] = None):
        self.lattices = lattices
        self.priors = priors
        self.rho = rho
        self.kernels = kernels or {}
        self.channels: Dict = {}
        self.ent_priors: Dict = {}
        self.unseen_values: Dict[str, int] = {}
        self._cache: Dict = {}

    def fit(self, ents, docs=None, sweep=None):
        import collections

        from ..lattices_r1 import PRIOR_ALPHA
        from ..lattices_text import smoothed_prior
        from ..rtg import feasible_thresholds, solve_rtg
        from .channel import backoff_kernel, realised_channel

        keep = set(docs) if docs is not None else None
        k_val = backoff_kernel(sweep or ents, docs=docs, identity=True, value=True)
        for fam, lat in self.lattices.items():
            pr = self.priors[fam]
            q = solve_rtg(lat, pr, max(self.rho, feasible_thresholds(pr)["beta_min"]),
                          kernel=self.kernels.get(fam)).q
            counts = collections.Counter(e.value for e in ents
                                         if e.family == fam and (keep is None or e.doc_id in keep))
            self.ent_priors[fam] = smoothed_prior(counts, lat.values, PRIOR_ALPHA)
            self.channels[fam] = realised_channel(q, k_val.get(fam, {}), lat)
        return self

    def top1(self, family: str, node: str) -> Optional[str]:
        from .channel import bayes_top1

        if (family, node) not in self._cache:
            q = self.channels.get(family)
            if q is None:
                return None
            self._cache[(family, node)] = bayes_top1(q, self.ent_priors[family], node)
        return self._cache[(family, node)]

    def losses(self, pairs, scorer, docs=None, metric: str = "score") -> Dict[str, float]:
        return node_losses(self, pairs, scorer, docs=docs, metric=metric)


class A3Plus:
    """One learned inverter per family, fitted on the released nodes of a render."""

    def __init__(self, lattices: Dict):
        self.lattices = lattices
        self.models: Dict = {}
        self.unseen_values: Dict[str, int] = {}

    def fit(self, pairs, docs=None):
        from ..adversary import LearnedInverterAdversary

        keep = set(docs) if docs is not None else None
        by_fam: Dict[str, list] = {}
        for fam, doc_id, value, node in pairs:
            if keep is None or doc_id in keep:
                by_fam.setdefault(fam, []).append((value, node))
        for fam, fp in by_fam.items():
            self.models[fam] = LearnedInverterAdversary(self.lattices[fam],
                                                        name=f"A3plus_{fam}").fit(fp)
        return self

    def top1(self, family: str, node: str) -> Optional[str]:
        m = self.models.get(family)
        return m.top1(node) if m is not None else None

    def losses(self, pairs, scorer, docs=None, metric: str = "score") -> Dict[str, float]:
        """Per-document mean score (or leak) over the held-out documents — one row of the L matrix."""
        return node_losses(self, pairs, scorer, docs=docs, metric=metric)


class A3PlusAllMentions:
    """A3⁺ for an attacker who reads every mention of an entity, not only its finest one.

    The gate judges each sentence on its own, so one entity can be released at different nodes in different
    sentences, and *how often* it was refused depends on its value.  Keeping only the finest node throws that
    signal away; this inverter keeps it.  Features: multi-hot over the lattice nodes the entity's mentions
    show.  If it beats the finest-node inverter, the gate leaks through the pattern of its refusals and a
    certificate on the finest node understates what an attacker can do.
    """

    def __init__(self, lattices: Dict):
        self.lattices = lattices
        self.models: Dict = {}

    def _x(self, fam: str, released_all):
        import numpy as np

        lat = self.lattices[fam]
        x = np.zeros(len(lat.nodes))
        for r in released_all:
            x[lat.nodes.index(r)] = 1.0
        return x

    def fit(self, ents, docs=None):
        import numpy as np
        from sklearn.linear_model import LogisticRegression

        keep = set(docs) if docs is not None else None
        by: Dict[str, list] = {}
        for e in ents:
            if keep is None or e.doc_id in keep:
                by.setdefault(e.family, []).append(e)
        for fam, es in by.items():
            y = [e.value for e in es]
            if len(set(y)) < 2:
                self.models[fam] = ("const", y[0])
                continue
            X = np.stack([self._x(fam, e.released_all or (e.released,)) for e in es])
            self.models[fam] = ("clf", LogisticRegression(C=50.0, max_iter=2000).fit(X, y))
        return self

    def top1(self, fam: str, released_all) -> Optional[str]:
        m = self.models.get(fam)
        if m is None:
            return None
        if m[0] == "const":
            return m[1]
        return m[1].predict(self._x(fam, released_all)[None, :])[0]
