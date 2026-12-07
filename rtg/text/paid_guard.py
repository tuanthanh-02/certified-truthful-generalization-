"""The spending chokepoint of docs/experiments.md §4.8.  Every paid call goes through ``arm`` first.

The rule the design asks for is not discipline but code:

* the pool (cal/test) is refused outright until the pre-registration is frozen and its hash matches, so a
  paid run on the evaluation data cannot happen by accident or by a wrong ``--instance``;
* on build only two budget groups exist, ``rtg-bakeoff`` ($2) and ``rtg-bridge`` ($5), and the cap is the
  group's, not the command's — a second command in the same group inherits what the first already spent;
* every caller supports ``--dry-run``, which prints the estimate and sends nothing.

The accounting itself is ``rtg.text.usage``: a ledger with a cap per budget group, which records what a
call really cost.  ``arm`` only sets the group and the cap and then asks that meter.  It has to run
**before** the first metered call, because ``rtg.text.usage.Meter`` reads the group and the cap from the
environment when it is built and then caches itself; ``arm`` refuses rather than silently leaving a run
uncapped.

    from rtg.text.paid_guard import arm, estimate_usd
    cost = estimate_usd("gpt-4o-mini", prompts, out_tokens=120)
    if not arm("rtg-bakeoff", "r1-build", cost, dry_run=args.dry_run, what="P-span, 40 documents"):
        return                      # a dry run, or the estimate does not fit: nothing was sent
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Optional, Sequence

ROOT = Path(__file__).resolve().parents[2]
PREREG = ROOT / "runs" / "rtg" / "prereg.json"

# §4.8: the development round is free, so these are the only two groups that may spend on build.
BUILD_CAPS = {"rtg-bakeoff": 2.00, "rtg-bridge": 5.00}
POOL_GROUP = "rtg-final"            # the one paid run, only after the prereg is frozen
POOL_CAP = 25.00                    # §4.8 "Final evaluation": ≈ $9–25


def is_pool(instance: str) -> bool:
    """Whether an instance name names the evaluation data.  Unknown names count as pool: a typo must fail
    closed, never open."""
    parts = instance.replace("_", "-").split("-")
    if "pool" in parts:
        return True
    return "build" not in parts


def refuse(msg: str) -> None:
    sys.stderr.write(f"\n[paid_guard] NOT SENT: {msg}\n")
    sys.stderr.flush()
    raise SystemExit(3)


def covered_instances(doc: dict) -> set:
    """The evaluation instances a frozen pre-registration actually decides.

    A prereg fixes a design for one development split and the pool that goes with it: ``instance`` names
    the build side, and the pool side is the same name with ``build`` replaced by ``pool``.  A prereg may
    also list ``covers`` explicitly, for a freeze written to span more than one.
    """
    named = {doc.get("instance")} | set(doc.get("covers") or ())
    out = set()
    for name in named:
        if not name:
            continue
        out.add(name)
        out.add(name.replace("build", "pool") if "build" in name else name)
    return out


def prereg_ok(path: Optional[Path] = None, instance: Optional[str] = None) -> tuple[bool, str]:
    """Whether a frozen pre-registration is present, self-consistent, and about ``instance``.

    The file carries its own ``sha256`` over the canonical JSON of everything else, so a later edit to the
    frozen design shows up here.  ``experiments/prereg.py`` writes it; until that exists this returns
    False, which is what keeps the pool unreachable.

    Scope is checked too, and that was missing until 2026-11-17: the freeze of 2026-11-14 is about
    ``r1-build`` and its pool, while a second corpus (``r2-pool``) would have passed this gate on the
    strength of *someone else's* frozen design.  R2 does appear in that document, but only as extra cells
    of the lattice comparison, under a scope line that says no mechanism change -- which is not a
    pre-registered text evaluation.  Spending the evaluation budget on an evaluation nobody registered is
    the one thing §4.8 exists to prevent, so an instance outside the freeze is refused here.
    """
    path = Path(path or PREREG)
    if not path.exists():
        return False, f"no frozen pre-registration at {path}"
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as e:
        return False, f"{path} is not valid JSON ({e})"
    claimed = doc.pop("sha256", None)
    if not claimed:
        return False, f"{path} carries no sha256"
    actual = hashlib.sha256(json.dumps(doc, sort_keys=True, separators=(",", ":"),
                                       ensure_ascii=False).encode("utf-8")).hexdigest()
    if actual != claimed:
        return False, f"{path} hash mismatch: frozen {claimed[:12]}…, now {actual[:12]}…"
    # A hash only says the file has not changed; it says nothing about whether the design is *decided*.
    # ``experiments/prereg.py`` records what is still open in ``unfrozen``, and a paid run on the pool
    # while any of it is open would be spending on a configuration that is not fixed — the attacker
    # snapshot above all.  So the gate requires the list to be empty, not merely present.  (2026-11-11:
    # adding the self-signed hash made this function pass with four items still open, which would have
    # opened the pool on a half-decided design.)
    open_items = doc.get("unfrozen") or {}
    if open_items:
        return False, (f"{path} is signed but {len(open_items)} choice(s) are still open "
                       f"({', '.join(sorted(open_items))}); §4.8 allows the pool only on a fixed design")
    if instance is not None:
        covered = covered_instances(doc)
        if instance not in covered:
            return False, (f"{path} freezes the design for {', '.join(sorted(covered))}, not "
                           f"'{instance}'; §4.8 allows an evaluation split only on a design registered "
                           f"for it, so freeze one for '{instance}' first")
    return True, f"frozen {claimed[:12]}… ({doc.get('frozen_at', 'no date')})"


def estimate_usd(model: str, prompts: Sequence[str], out_tokens: int = 120) -> float:
    """What ``prompts`` would cost on ``model``, input counted exactly and output assumed.

    The tokenizer is o200k_base, which is what gpt-4o* and gpt-4.1* use; for any other model it is only an
    approximation, and a wrong estimate here cannot overspend because the cap is enforced separately.
    """
    from .usage import cost_usd, price_of

    if price_of(model) is None:
        return 0.0          # a local candidate (vLLM) or any unpriced model: free, nothing to estimate
    try:
        import tiktoken

        enc = tiktoken.get_encoding("o200k_base")
        t_in = sum(len(enc.encode(p)) for p in prompts)
    except Exception:                                  # no tiktoken, or no cached encoding: 4 chars/token
        t_in = sum(len(p) for p in prompts) // 4
    return cost_usd(model, t_in, out_tokens * len(prompts)) or 0.0


def arm(group: str, instance: str, estimate: float = 0.0, dry_run: bool = False, what: str = "",
        prereg: Optional[Path] = None) -> bool:
    """Set the budget group and cap, and say whether the caller may now send.

    Returns False only for a dry run — every other refusal exits (3), because a caller that carried on
    would be spending outside a cap.
    """
    from . import usage

    pool = is_pool(instance)
    if pool:
        ok, why = prereg_ok(prereg, instance=instance)
        if not ok:
            refuse(f"instance '{instance}' is evaluation data and {why}. §4.8 allows the pool only after "
                   f"the pre-registration is frozen.")
        if group != POOL_GROUP:
            refuse(f"instance '{instance}' is evaluation data, so the budget group must be "
                   f"'{POOL_GROUP}', not '{group}'.")
        cap = POOL_CAP
    else:
        if group not in BUILD_CAPS:
            refuse(f"'{group}' is not a build budget group. §4.8 allows only "
                   f"{', '.join(sorted(BUILD_CAPS))} on build.")
        cap = BUILD_CAPS[group]

    if usage._METER is not None and usage._METER.tag.split("/")[0] != group:
        refuse(f"the usage meter is already open on group '{usage._METER.tag}', so a cap for '{group}' "
               f"would not apply.  Call arm() before the first paid call.")
    os.environ["RTG_RUN_TAG"] = group
    os.environ["RTG_BUDGET_USD"] = f"{cap:.2f}"
    m = usage.meter()

    spent = m.prior + m.spent
    head = f"[paid_guard] group '{group}' on '{instance}': ${spent:.4f} of ${cap:.2f} already spent"
    if estimate:
        print(f"{head}; {what or 'this command'} is estimated at ${estimate:.4f} "
              f"(→ ${spent + estimate:.4f})", flush=True)
    else:
        print(head, flush=True)
    if dry_run:
        print("[paid_guard] --dry-run: nothing sent.", flush=True)
        return False
    # Checked here rather than by the meter, which stops with os._exit: right for a CLI, but it takes the
    # interpreter down with it, so neither a caller nor a test could observe the refusal.
    if estimate and spent + estimate > cap:
        m.flush()
        refuse(f"{what or 'this command'} is estimated at ${estimate:.4f}; group '{group}' has already "
               f"spent ${spent:.4f} of ${cap:.2f}.  Raise the cap in BUILD_CAPS only with the user's "
               f"approval.")
    return True
