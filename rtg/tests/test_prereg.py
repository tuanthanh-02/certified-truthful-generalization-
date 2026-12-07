"""The freeze must describe the code, and a drift must fail here rather than in the paper."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
# one source of truth: the guard owns the path, so a test cannot drift from the file that matters
from rtg.text.paid_guard import PREREG as FREEZE  # noqa: E402


def _run(*args):
    return subprocess.run([sys.executable, str(ROOT / "experiments" / "prereg.py"), *args],
                          capture_output=True, text=True, cwd=ROOT)


@pytest.mark.skipif(not FREEZE.exists(), reason="nothing frozen yet")
def test_the_code_has_not_drifted_from_the_frozen_prereg():
    """Everything downstream is gated on the freeze: the pool may not be scored and the paid attacker may
    not run until it holds.  A lattice edit, a split-rule change or a new POLITICS citation silently
    invalidates it, so the check runs here.

    If this fails, the fix is not to re-freeze until the change was *meant*: re-freeze on purpose and say
    so in the paper, or revert.
    """
    r = _run("--check")
    assert r.returncode == 0, f"the prereg has drifted:\n{r.stdout}\n{r.stderr}"


@pytest.mark.skipif(not FREEZE.exists(), reason="nothing frozen yet")
def test_the_freeze_is_never_silent_about_a_choice():
    """Each choice is either open with a reason or settled with a record — never simply absent.

    This started as "unfrozen must be non-empty", on the thought that a prereg listing nothing open reads
    as a claim that everything is decided.  That premise expired once everything *was* decided, and the
    assertion it left behind would have forced a fake open item.  The durable invariant is the one below:
    the document accounts for its choices either way, and every entry carries its reason.
    """
    st = json.loads(FREEZE.read_text(encoding="utf-8"))
    openi, settled = st.get("unfrozen") or {}, st.get("settled") or {}
    assert openi or settled, "the freeze says nothing about what was decided or when"
    for where, d in (("unfrozen", openi), ("settled", settled)):
        for key, why in d.items():
            assert why and why.strip(), f"{key} is listed under {where} with no reason"
    assert not set(openi) & set(settled), "a choice cannot be both open and settled"


@pytest.mark.skipif(not FREEZE.exists(), reason="nothing frozen yet")
def test_the_predicate_in_the_freeze_has_nothing_outstanding():
    """§4.3 wants a public sourced list before the freeze, so an uncited flag may not survive into it."""
    st = json.loads(FREEZE.read_text(encoding="utf-8"))
    p = st["politics_predicate_s"]
    assert not p["outstanding"], f"frozen with uncited banned flags: {p['outstanding']}"
    assert p["values"] and not set(p["values"]) & set(p["dropped"])


@pytest.mark.skipif(not FREEZE.exists(), reason="nothing frozen yet")
def test_the_frozen_splits_are_the_ones_every_measurement_used():
    st = json.loads(FREEZE.read_text(encoding="utf-8"))
    assert st["splits"]["build_n"] == 326 and st["splits"]["pool_n"] == 780
    assert "echr_dev.json excluded from both" in st["splits"]["rule"]


def test_the_freeze_is_the_file_the_spend_guard_reads_and_in_the_format_it_verifies():
    """The freeze exists to move one gate; writing it elsewhere means it moves nothing.

    ``paid_guard.prereg_ok`` reads one path and verifies a self-signed sha256 over the canonical JSON of
    everything else.  The first version of ``experiments/prereg.py`` wrote to ``data/prereg/`` with no
    hash, so "the prereg is frozen" was true and the pool stayed shut — which reads as though the gate had
    moved when it had not.
    """
    from rtg.text.paid_guard import PREREG

    assert FREEZE == PREREG, f"the writer and the guard disagree: {FREEZE} vs {PREREG}"
    st = json.loads(FREEZE.read_text(encoding="utf-8"))
    assert st.get("sha256") and st.get("frozen_at")


def test_a_signed_freeze_does_not_open_the_pool_while_a_choice_is_still_open():
    """A hash says the file has not changed; it does not say the design is decided.

    Adding the self-signed hash on 2026-11-11 made ``prereg_ok`` pass with the attacker snapshot still
    unpinned, which would have allowed a paid run on the pool against a configuration that was not fixed.
    The gate therefore requires ``unfrozen`` to be empty.  This test checks both directions on a copy, so
    it neither needs nor creates a real freeze.
    """
    import hashlib
    import tempfile

    from rtg.text.paid_guard import prereg_ok

    st = json.loads(FREEZE.read_text(encoding="utf-8"))

    def sign(doc):
        doc = {k: v for k, v in doc.items() if k != "sha256"}
        doc["sha256"] = hashlib.sha256(json.dumps(doc, sort_keys=True, separators=(",", ":"),
                                                  ensure_ascii=False).encode("utf-8")).hexdigest()
        return doc

    with tempfile.TemporaryDirectory() as d:
        open_path = Path(d) / "open.json"
        open_path.write_text(json.dumps(sign({**st, "unfrozen": {"attacker P": "not chosen"}})),
                             encoding="utf-8")
        ok, why = prereg_ok(open_path)
        assert not ok and "still open" in why, f"a half-decided freeze opened the pool: {why}"

        shut_path = Path(d) / "shut.json"
        shut_path.write_text(json.dumps(sign({**st, "unfrozen": {}})), encoding="utf-8")
        ok, why = prereg_ok(shut_path)
        assert ok, f"a fully decided freeze was refused: {why}"


def test_the_current_freeze_still_has_the_attacker_unpinned_so_the_pool_is_shut():
    """Guards the live state, not a hypothetical: while the paid bake-off has not run, the pool is shut."""
    from rtg.text.paid_guard import prereg_ok

    st = json.loads(FREEZE.read_text(encoding="utf-8"))
    ok, why = prereg_ok()
    if st["unfrozen"]:
        assert not ok, f"the pool is reachable although {sorted(st['unfrozen'])} are open"
    else:
        assert ok, why
