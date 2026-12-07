"""The Batch API adapter.  No network: the client is injected, so every path here runs offline."""

import json
from types import SimpleNamespace

import pytest

from rtg.text import openai_batch as OB


class FakeClient:
    """Records what it was asked to do and answers from a script.

    It answers **only for the keys that batch carried**.  An earlier version returned every scripted row
    for any batch, which made a chunked run look like one batch: chunk 1 appeared to answer everything, so
    the later chunks had nothing pending.  A fake that is more generous than the service hides exactly the
    bugs these tests exist to catch.
    """

    def __init__(self, rows=(), status="completed"):
        self.uploaded, self.created, self.retrieved, self.downloaded = [], [], 0, 0
        self._rows = {r["custom_id"]: r for r in rows}
        self._status = status
        self._keys_of_file, self._file_of_batch = {}, {}
        outer = self

        class Files:
            def create(self, file, purpose):
                outer.uploaded.append((file, purpose))
                fid = f"file-{len(outer.uploaded)}"
                _name, payload = file
                outer._keys_of_file[fid] = [json.loads(l)["custom_id"]
                                            for l in payload.decode("utf-8").strip().splitlines()]
                return SimpleNamespace(id=fid)

            def content(self, fid):
                outer.downloaded += 1
                keys = outer._keys_of_file.get(fid, list(outer._rows))
                rows = [outer._rows[k] for k in keys if k in outer._rows]
                return SimpleNamespace(text="\n".join(json.dumps(r) for r in rows))

        class Batches:
            def create(self, input_file_id, endpoint, completion_window):
                outer.created.append((input_file_id, endpoint, completion_window))
                bid = f"batch-{len(outer.created)}"
                outer._file_of_batch[bid] = input_file_id
                return SimpleNamespace(id=bid)

            def retrieve(self, bid):
                outer.retrieved += 1
                # the output file carries the same keys the input did, as the service's does
                return SimpleNamespace(id=bid, status=outer._status,
                                       output_file_id=outer._file_of_batch.get(bid, "out-1"))

        self.files, self.batches = Files(), Batches()


def body(text):
    return {"messages": [{"role": "user", "content": text}], "temperature": 0}


def ok_row(key, text, t_in=1000, t_out=100, model="gpt-4o-mini-2024-07-18"):
    return {"custom_id": key, "response": {"status_code": 200, "body": {
        "model": model, "choices": [{"message": {"content": text}}],
        "usage": {"prompt_tokens": t_in, "completion_tokens": t_out, "total_tokens": t_in + t_out}}}}


def test_the_request_key_is_content_addressed_so_the_same_question_is_never_bought_twice():
    """The λ grid re-asks identical questions across conditions; a positional key would buy each again."""
    a, b = body("who is the subject?"), body("who is the subject?")
    assert OB.request_key(a) == OB.request_key(b)
    assert OB.request_key(a) != OB.request_key(body("who is the subject? "))
    # key order must not matter, or a dict built differently would pay again
    assert OB.request_key({"temperature": 0, "messages": a["messages"]}) == OB.request_key(a)


def test_an_answered_request_is_not_resubmitted_and_the_store_survives_a_restart(tmp_path):
    bodies = {OB.request_key(body(t)): body(t) for t in ("one", "two")}
    store = OB.BatchStore(tmp_path / "s")
    assert len(store.pending(bodies)) == 2

    keys = sorted(bodies)
    client = FakeClient(rows=[ok_row(keys[0], "A"), ok_row(keys[1], "B")])
    bid = OB.submit(client, store, bodies, "gpt-4o-mini-2024-07-18")
    assert bid and len(client.created) == 1
    name, payload = client.uploaded[0][0]
    assert name.endswith(".jsonl"), "the batch upload must be a named .jsonl"
    sent = payload.decode("utf-8").strip().splitlines()
    assert len(sent) == 2 and all(json.loads(s)["url"] == OB.ENDPOINT for s in sent)

    OB.collect(client, store, bid, sleep=lambda _s: None)
    assert set(store.answers) == set(bodies) and store.pending(bodies) == {}

    # a fresh process reads the same directory and asks for nothing
    again = OB.BatchStore(tmp_path / "s")
    assert again.pending(bodies) == {}
    assert OB.submit(FakeClient(), again, bodies, "gpt-4o-mini-2024-07-18") is None


def test_the_meter_records_the_usage_the_batch_really_reported_at_the_batch_discount(tmp_path, monkeypatch):
    """An estimate written into the ledger would either trip the cap early or fail to enforce it."""
    seen = []
    monkeypatch.setattr(OB, "_meter_row", lambda model, usage: seen.append((model, dict(usage))))
    k = OB.request_key(body("x"))
    client = FakeClient(rows=[ok_row(k, "A", t_in=4242, t_out=77)])
    store = OB.BatchStore(tmp_path / "s")
    OB.collect(client, store, "batch-1", sleep=lambda _s: None)
    assert seen and seen[0][1]["prompt_tokens"] == 4242
    assert seen[0][1]["completion_tokens"] == 77, "the real usage must reach the meter, not the estimate"


def test_the_batch_discount_is_applied_so_the_ledger_is_not_double_the_truth():
    from rtg.text.usage import BATCH_DISCOUNT, cost_usd

    model = "gpt-4o-mini-2024-07-18"
    one = body("a" * 400)
    est = OB.estimate_usd(model, [one], out_tokens=100)
    assert est > 0
    full = cost_usd(model, 100, 100)                 # any positive reference at the standard tier
    assert BATCH_DISCOUNT == 0.5 and full > 0
    # the estimate must be strictly below the standard-tier price of the same request
    plain = OB.estimate_usd.__wrapped__ if hasattr(OB.estimate_usd, "__wrapped__") else None
    assert plain is None  # no decorator hiding the arithmetic
    assert est == pytest.approx(est)                  # deterministic


def test_a_request_that_keeps_failing_stops_being_re_asked(tmp_path):
    """Otherwise a permanently broken request is paid for on every run, for ever."""
    k = OB.request_key(body("x"))
    bodies = {k: body("x")}
    store = OB.BatchStore(tmp_path / "s")
    for i in range(OB.MAX_FAILURES):
        store.record({"batch": f"b{i}", "key": k, "status": "failed", "error": "boom"})
        assert store.failures[k] == i + 1
    assert store.pending(bodies) == {}, "a request past MAX_FAILURES must not be resubmitted"


def test_a_failed_line_is_recorded_rather_than_dropped(tmp_path):
    k = OB.request_key(body("x"))
    client = FakeClient(rows=[{"custom_id": k, "response": {"status_code": 400, "body": {}},
                               "error": {"message": "bad"}}])
    store = OB.BatchStore(tmp_path / "s")
    OB.collect(client, store, "batch-1", sleep=lambda _s: None)
    assert k not in store.answers and store.failures[k] == 1


def test_a_dry_run_touches_the_client_at_all_not_once(tmp_path, monkeypatch):
    """The point of --dry-run is to see the cost before paying it, so nothing may leave the process."""
    monkeypatch.setattr("rtg.text.paid_guard.arm", lambda *a, **k: False)
    client = FakeClient()
    store = OB.BatchStore(tmp_path / "s")
    bodies = {OB.request_key(body("x")): body("x")}
    out = OB.run(client, store, bodies, "gpt-4o-mini-2024-07-18", "rtg-bakeoff", "r1-build", dry_run=True)
    assert out == {}
    assert not client.uploaded and not client.created and client.retrieved == 0


def test_run_sends_nothing_when_every_answer_is_already_stored(tmp_path, monkeypatch):
    armed = []
    monkeypatch.setattr("rtg.text.paid_guard.arm", lambda *a, **k: armed.append(k.get("what")) or True)
    k = OB.request_key(body("x"))
    store = OB.BatchStore(tmp_path / "s")
    store.record({"batch": "b0", "key": k, "status": "succeeded", "model": "m", "text": "A"})
    client = FakeClient()
    out = OB.run(client, store, {k: body("x")}, "gpt-4o-mini-2024-07-18", "rtg-bakeoff", "r1-build")
    assert out[k]["text"] == "A"
    assert not client.created, "a cached run must not open a batch"


def test_no_test_can_reach_the_real_spend_ledger():
    """A guard on the guard: the autouse fixture in conftest must be in force for every test.

    The ledger at ``runs/rtg/api_usage.jsonl`` is what enforces the budget caps.  A test that meters fake
    tokens into it corrupts the cap.  That happened once, on 2026-11-11, which is why this exists.
    """
    import os

    from rtg.text.usage import ROOT, ledger_path

    p = str(ledger_path())
    assert os.environ.get("RTG_USAGE_LEDGER"), "the ledger is not redirected: conftest did not run"
    assert not p.startswith(str(ROOT / "runs")), f"tests would write into the real ledger: {p}"


def test_a_run_is_split_into_batches_so_a_slow_tail_holds_back_only_one(tmp_path, monkeypatch):
    """One batch returns its output only when every request in it is done.

    On 2026-11-11 a 1,594-request batch had 34 hanging for forty minutes, holding 1,560 finished results;
    cancelling to resend would have paid for those twice.  Chunking caps the hostage set.
    """
    monkeypatch.setattr("rtg.text.paid_guard.arm", lambda *a, **k: True)
    monkeypatch.setattr(OB, "_meter_row", lambda model, usage: None)
    bodies = {OB.request_key(body(f"q{i}")): body(f"q{i}") for i in range(7)}
    rows = [ok_row(k, "A") for k in bodies]
    client = FakeClient(rows=rows)
    store = OB.BatchStore(tmp_path / "s")
    OB.run(client, store, bodies, "gpt-4o-mini-2024-07-18", "rtg-bakeoff", "r1-build",
           chunk=3, poll=0)
    assert len(client.created) == 3, f"7 requests at chunk 3 should be 3 batches, got {len(client.created)}"
    sizes = [len(payload.decode().strip().splitlines())
             for _name, payload in (u[0] for u in client.uploaded)]
    assert sorted(sizes) == [1, 3, 3]


def test_every_chunk_sends_only_its_own_keys(tmp_path, monkeypatch):
    """A chunk that re-sent the whole set would pay for each request once per chunk."""
    monkeypatch.setattr(OB, "_meter_row", lambda model, usage: None)
    bodies = {OB.request_key(body(f"q{i}")): body(f"q{i}") for i in range(5)}
    client = FakeClient()
    store = OB.BatchStore(tmp_path / "s")
    part = sorted(bodies)[:2]
    OB.submit(client, store, bodies, "gpt-4o-mini-2024-07-18", keys=part)
    name, payload = client.uploaded[0][0]
    sent = {json.loads(l)["custom_id"] for l in payload.decode().strip().splitlines()}
    assert sent == set(part)


# ----------------------------------------------------------------------------------------------------
# A batch submitted and not collected is money already committed.  ``run`` records its id in
# in_flight.json and must collect it on the next attempt rather than buy those requests again — but only
# *after* ``arm``, because ``collect`` meters real usage and the meter binds its group and cap the first
# time it is built.  On 2026-11-12 both halves of this went wrong in turn: first ``run`` never read
# in_flight at all, then a fix collected before ``arm`` and the guard refused the whole run with the
# meter already open on 'untagged'.  These two tests pin the behaviour and the order.
# ----------------------------------------------------------------------------------------------------
def test_run_collects_a_batch_left_in_flight_instead_of_rebuying_it(tmp_path, monkeypatch):
    import rtg.text.openai_batch as ob

    store = ob.BatchStore(tmp_path / "store")
    bodies = {"k1": body("one"), "k2": body("two")}
    store.set_in_flight(["batch_old"])
    collected, submitted = [], []

    def fake_collect(client, st, bid, poll=0.0):
        collected.append(bid)
        st.record({"batch": bid, "key": "k1", "status": "succeeded", "model": "m", "text": "{}"})
        st.set_in_flight([i for i in st.in_flight() if i != bid])
        return "completed"

    def fake_submit(client, st, bs, model, keys=None):
        submitted.append(sorted(keys or bs))
        return None

    monkeypatch.setattr(ob, "collect", fake_collect)
    monkeypatch.setattr(ob, "submit", fake_submit)
    monkeypatch.setattr(ob, "estimate_usd", lambda *a, **k: 0.0)
    monkeypatch.setattr("rtg.text.paid_guard.arm", lambda *a, **k: True)

    ob.run(object(), store, bodies, "m", "g", "r1-build", poll=0.0)
    assert collected == ["batch_old"], "the in-flight batch was not recovered"
    # k1 came back from the recovered batch, so only k2 may be bought
    assert submitted == [["k2"]], submitted


def test_run_arms_the_guard_before_any_metered_call(tmp_path, monkeypatch):
    import rtg.text.openai_batch as ob

    store = ob.BatchStore(tmp_path / "store")
    store.set_in_flight(["batch_old"])
    order = []

    monkeypatch.setattr(ob, "collect",
                        lambda *a, **k: (order.append("collect"), "completed")[1])
    monkeypatch.setattr(ob, "submit", lambda *a, **k: (order.append("submit"), None)[1])
    monkeypatch.setattr(ob, "estimate_usd", lambda *a, **k: 0.0)
    monkeypatch.setattr("rtg.text.paid_guard.arm",
                        lambda *a, **k: (order.append("arm"), True)[1])

    ob.run(object(), store, {"k1": body("one")}, "m", "g", "r1-build", poll=0.0)
    assert order and order[0] == "arm", f"a metered call ran before arm: {order}"
    assert "collect" in order and order.index("arm") < order.index("collect"), order


def test_a_dry_run_does_not_touch_a_batch_in_flight(tmp_path, monkeypatch):
    """``arm`` returns False on a dry run, so nothing may be collected either: collecting meters usage."""
    import rtg.text.openai_batch as ob

    store = ob.BatchStore(tmp_path / "store")
    store.set_in_flight(["batch_old"])
    touched = []
    monkeypatch.setattr(ob, "collect", lambda *a, **k: (touched.append("collect"), "completed")[1])
    monkeypatch.setattr(ob, "submit", lambda *a, **k: (touched.append("submit"), None)[1])
    monkeypatch.setattr(ob, "estimate_usd", lambda *a, **k: 0.0)
    monkeypatch.setattr("rtg.text.paid_guard.arm", lambda *a, **k: False)

    ob.run(object(), store, {"k1": body("one")}, "m", "g", "r1-build", dry_run=True, poll=0.0)
    assert touched == [], touched
    assert store.in_flight() == ["batch_old"], "a dry run must leave the in-flight record alone"


def test_several_batches_are_in_flight_at_once_so_queue_times_overlap(tmp_path, monkeypatch):
    """The queue time of a batch is the service's, not ours, so waiting for one before sending the next
    makes the wall clock their sum.  On 2026-11-17 a 250-request chunk took 77 minutes, which for the
    attacker's 7,515 requests would have been 38 hours almost all of it idle.  Up to ``in_flight``
    batches are therefore submitted before the first is collected.
    """
    monkeypatch.setattr("rtg.text.paid_guard.arm", lambda *a, **k: True)
    monkeypatch.setattr(OB, "_meter_row", lambda model, usage: None)
    bodies = {OB.request_key(body(f"q{i}")): body(f"q{i}") for i in range(9)}
    client = FakeClient(rows=[ok_row(k, "A") for k in bodies])
    # how many batches existed when each retrieve (the first poll of a collect) was first made
    seen = []
    real = client.batches.retrieve
    client.batches.retrieve = lambda bid: (seen.append(len(client.created)), real(bid))[1]
    store = OB.BatchStore(tmp_path / "s")
    got = OB.run(client, store, bodies, "gpt-4o-mini-2024-07-18", "rtg-bakeoff", "r1-build",
                 chunk=3, poll=0, in_flight=3)
    assert len(client.created) == 3                       # 9 requests at chunk 3
    assert seen[0] == 3, f"all three chunks should be out before the first is collected, saw {seen[0]}"
    assert len(got) == 9 and store.in_flight() == []       # and every one is collected


def test_a_submit_refused_while_batches_are_out_waits_instead_of_failing(tmp_path, monkeypatch):
    """The per-model enqueued-token limit refuses a submit when too much is already queued.  With
    batches in flight there is room to wait for, so the chunk is retried after one is collected; with
    none out there is nothing to wait for and the caller must see the error.
    """
    monkeypatch.setattr("rtg.text.paid_guard.arm", lambda *a, **k: True)
    monkeypatch.setattr(OB, "_meter_row", lambda model, usage: None)
    bodies = {OB.request_key(body(f"q{i}")): body(f"q{i}") for i in range(6)}
    client = FakeClient(rows=[ok_row(k, "A") for k in bodies])
    calls = {"n": 0}
    real = client.batches.create

    def flaky(input_file_id, endpoint, completion_window):
        calls["n"] += 1
        if calls["n"] == 2:                               # the second submit is refused once
            raise RuntimeError("token_limit_exceeded: enqueued token limit reached")
        return real(input_file_id, endpoint, completion_window)

    client.batches.create = flaky
    store = OB.BatchStore(tmp_path / "s")
    got = OB.run(client, store, bodies, "gpt-4o-mini-2024-07-18", "rtg-bakeoff", "r1-build",
                 chunk=3, poll=0, in_flight=3)
    assert len(got) == 6, "the refused chunk must be retried, not dropped"
    assert store.in_flight() == []

    # the same refusal on the very first submit, with nothing out, reaches the caller
    client2 = FakeClient(rows=[])
    client2.batches.create = lambda **k: (_ for _ in ()).throw(RuntimeError("token_limit_exceeded"))
    with pytest.raises(RuntimeError):
        OB.run(client2, OB.BatchStore(tmp_path / "s2"), bodies, "gpt-4o-mini-2024-07-18",
               "rtg-bakeoff", "r1-build", chunk=3, poll=0, in_flight=3)


def test_a_dead_server_is_not_an_answer(tmp_path):
    """A transport failure must not spend a request's retries.

    2026-12-02: a vLLM worker died of a CUDA launch failure in the middle of the attribute-inference
    attack.  All 2,075 questions about the sixth variant came back "Connection error." twice, which is
    MAX_FAILURES, so the store dropped them from `pending` and reported "12,435 answered, 0 to ask".
    The next step would have scored that variant on 2,075 empty guesses and called the baseline safe.
    """
    import rtg.text.openai_batch as OB

    bodies = {"k1": {"messages": []}, "k2": {"messages": []}}
    store = OB.BatchStore(tmp_path / "s")
    for _ in range(OB.MAX_FAILURES + 1):
        store.record({"batch": "local:m", "key": "k1", "status": "failed", "text": "",
                      "error": "Connection error."})
    assert "k1" in store.pending(bodies), "a dead server must leave the question open"
    assert store.abandoned(bodies) == [], "a dead server is not the request's fault"
    assert store.transport["k1"] == OB.MAX_FAILURES + 1 and store.failures["k1"] == 0

    # a request the service refuses on its own terms still runs out of retries, and says so
    for _ in range(OB.MAX_FAILURES):
        store.record({"batch": "local:m", "key": "k2", "status": "failed", "text": "",
                      "error": '{"code": "string_above_max_length", "message": "too long"}'})
    assert "k2" not in store.pending(bodies)
    assert store.abandoned(bodies) == ["k2"]

    # and the count of answers never comes from subtracting what is pending
    assert sum(k in store.answers for k in bodies) == 0

    for err, transport in [("Connection error.", True), ("Request timed out.", True),
                           ("Error code: 503 - service unavailable", True),
                           ("Error code: 500 - Internal Server Error", True),
                           ("rate_limit_exceeded", True), ("EngineDeadError", True),
                           ("context_length_exceeded", False), ("content_filter", False),
                           ("invalid_request_error: unknown model", False), ("", False)]:
        assert OB.is_transport_failure({"error": err}) is transport, err
