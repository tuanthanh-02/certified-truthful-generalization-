"""The chokepoint of §4.8.  Nothing here reaches a network: ``arm`` only reads the ledger and sets a cap."""

import hashlib
import json
import os

import pytest

from rtg.text import paid_guard as G


@pytest.fixture(autouse=True)
def fresh(tmp_path, monkeypatch):
    """A ledger of its own per test, and a meter that has not been built yet."""
    from rtg.text import usage

    monkeypatch.setenv("RTG_USAGE_LEDGER", str(tmp_path / "ledger.jsonl"))
    monkeypatch.setattr(usage, "_METER", None)
    yield
    monkeypatch.setattr(usage, "_METER", None)


def test_an_unknown_instance_counts_as_pool():
    """A typo must fail closed: the expensive data is the default, not the cheap data."""
    assert not G.is_pool("r1-build")
    assert not G.is_pool("r2-build")
    assert G.is_pool("r1-pool")
    assert G.is_pool("r1_pool")
    assert G.is_pool("r1-biuld")            # a typo is not build, so it is treated as the pool
    assert G.is_pool("")


def test_the_pool_is_refused_while_no_prereg_is_frozen(tmp_path):
    missing = tmp_path / "nope.json"
    with pytest.raises(SystemExit) as e:
        G.arm(G.POOL_GROUP, "r1-pool", 0.01, prereg=missing)
    assert e.value.code == 3


def test_a_frozen_prereg_must_hash_to_what_it_claims(tmp_path):
    doc = {"frozen_at": "2026-11-01", "beta": 0.5}
    body = json.dumps(doc, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    good = tmp_path / "ok.json"
    good.write_text(json.dumps({**doc, "sha256": hashlib.sha256(body.encode()).hexdigest()}))
    ok, why = G.prereg_ok(good)
    assert ok and "frozen" in why

    tampered = json.loads(good.read_text())
    tampered["beta"] = 0.8                   # the frozen design was edited after freezing
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps(tampered))
    ok, why = G.prereg_ok(bad)
    assert not ok and "mismatch" in why

    unsigned = tmp_path / "unsigned.json"
    unsigned.write_text(json.dumps(doc))
    assert G.prereg_ok(unsigned) == (False, f"{unsigned} carries no sha256")


def test_build_allows_only_the_two_groups_of_the_design():
    assert set(G.BUILD_CAPS) == {"rtg-bakeoff", "rtg-bridge"}
    assert G.BUILD_CAPS == {"rtg-bakeoff": 2.00, "rtg-bridge": 5.00}
    with pytest.raises(SystemExit) as e:
        G.arm("rtg-whatever", "r1-build", 0.01)
    assert e.value.code == 3


def test_arm_sets_the_group_cap_and_a_dry_run_sends_nothing(capsys):
    assert G.arm("rtg-bakeoff", "r1-build", 0.42, dry_run=True, what="P-span") is False
    assert os.environ["RTG_RUN_TAG"] == "rtg-bakeoff"
    assert os.environ["RTG_BUDGET_USD"] == "2.00"
    out = capsys.readouterr().out
    assert "$0.4200" in out and "dry-run" in out
    assert G.arm("rtg-bakeoff", "r1-build", 0.42, what="P-span") is True


def test_an_estimate_over_the_cap_is_refused_before_anything_is_sent():
    with pytest.raises(SystemExit) as e:
        G.arm("rtg-bakeoff", "r1-build", 99.0, what="far too much")
    assert e.value.code == 3        # refused before the batch leaves


def test_the_cap_counts_what_the_group_already_spent(tmp_path, monkeypatch):
    """The cap belongs to the group, so a second command inherits the first one's spend."""
    led = tmp_path / "ledger.jsonl"
    led.write_text(json.dumps({"tag": "rtg-bakeoff", "cost_usd": 1.95, "model": "gpt-4o-mini"}) + "\n")
    monkeypatch.setenv("RTG_USAGE_LEDGER", str(led))
    with pytest.raises(SystemExit) as e:
        G.arm("rtg-bakeoff", "r1-build", 0.20, what="the straw that breaks it")
    assert e.value.code == 3


def test_estimate_usd_counts_the_prompt_and_prices_it():
    cheap = G.estimate_usd("gpt-4o-mini", ["hello world"] * 10, out_tokens=10)
    dear = G.estimate_usd("gpt-4.1-mini", ["hello world"] * 10, out_tokens=10)
    assert 0 < cheap < dear                      # gpt-4.1-mini is the dearer candidate of §4.6b
    assert G.estimate_usd("gpt-4o-mini", [], out_tokens=10) == 0.0


def test_a_local_candidate_is_free_and_does_not_crash_the_estimate():
    """The bake-off's local candidates are served names with no price row; cost_usd unpacks price_of()
    and raised TypeError on them, which killed the GPU run before it started (2026-10-30)."""
    assert G.estimate_usd("qwen3-30b-a3b", ["hello"] * 5, out_tokens=10) == 0.0
    assert G.estimate_usd("gemma4-26b", ["hello"] * 5) == 0.0
    assert G.arm("rtg-bakeoff", "r1-build", 0.0, what="a local candidate") is True


# --------------------------------------------------------------- the freeze has to be about this split
# Until 2026-11-17 ``prereg_ok`` asked only whether *a* frozen pre-registration existed and still
# hashed.  A second corpus would therefore have reached the pool, and spent the evaluation budget, on
# the strength of the design registered for the first one.  R2 is named in that document, but only as
# extra cells of the lattice comparison under a scope line that forbids a mechanism change, which is not
# a registered text evaluation.

def _frozen(tmp_path, instance="r1-build", covers=None, **extra):


    doc = {"version": "test", "instance": instance, "unfrozen": {}, "frozen_at": "2026-11-17", **extra}
    if covers:
        doc["covers"] = covers
    body = json.dumps(doc, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    doc["sha256"] = hashlib.sha256(body.encode("utf-8")).hexdigest()
    p = tmp_path / "prereg.json"
    p.write_text(json.dumps(doc), encoding="utf-8")
    return p


def test_a_freeze_for_one_split_does_not_open_another(tmp_path):
    p = _frozen(tmp_path, instance="r1-build")
    assert G.prereg_ok(p, instance="r1-pool")[0], "the pool of the registered build must be allowed"
    ok, why = G.prereg_ok(p, instance="r2-pool")
    assert not ok and "r2-pool" in why and "r1-build" in why


def test_an_explicit_covers_list_extends_the_freeze(tmp_path):
    p = _frozen(tmp_path, instance="r1-build", covers=["r2-build"])
    assert G.prereg_ok(p, instance="r2-pool")[0]
    assert not G.prereg_ok(p, instance="r3-pool")[0]


def test_omitting_the_instance_still_checks_the_signature(tmp_path):
    """Callers that pass no instance keep the old behaviour, so the scope check cannot hide a bad hash."""
    p = _frozen(tmp_path)
    assert G.prereg_ok(p)[0]
    p.write_text(p.read_text(encoding="utf-8").replace('"test"', '"edited"'), encoding="utf-8")
    assert not G.prereg_ok(p)[0]
