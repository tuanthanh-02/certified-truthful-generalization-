"""Tests for rtg/compare.py — the one place the price of determinism is measured."""

import pytest


# ------------------------------------------------------------------- rtg/compare.py (added 2026-11-10)
def test_the_comparison_matches_at_the_posterior_not_at_rho():
    """The bug this module exists to prevent: crediting RTG for a weaker guarantee.

    Det-OPT's integral solution usually achieves a posterior *below* the ρ it was asked for, so comparing
    both "at ρ" lets RTG keep the looser bound and look cheaper for it.  ``compare`` re-solves RTG at the
    posterior Det-OPT achieved, so the two rows must report the same protection.
    """
    from rtg.compare import compare
    from rtg.lattices_text import load
    from rtg.lattices_r1 import OUT

    lat, _render, prior = load(OUT / "r1_org.json")
    c = compare(lat, prior, rho=0.40, family="ORG", time_limit=60)
    assert c.det_cost is not None, "ORG is small; the MILP has to finish"
    assert c.rtg_post == pytest.approx(c.det_post, abs=1e-6), \
        "both rows must sit at the same posterior or the saving is not a saving"
    assert c.det_post <= 0.40 + 1e-9, "Det-OPT may overshoot into more protection, never less"
    assert c.saved == pytest.approx(c.det_cost - c.rtg_cost)


def test_a_saving_is_only_reported_when_det_opt_is_proven_optimal():
    """An early-stopping MILP returns a *higher* cost, which inflates the saving — so the flag matters."""
    from rtg.compare import compare
    from rtg.lattices_text import load
    from rtg.lattices_r1 import OUT

    lat, _render, prior = load(OUT / "r1_org.json")
    c = compare(lat, prior, rho=0.40, family="ORG", time_limit=60)
    assert c.certified is True and c.status == "optimal"
    assert abs(c.det_cost - c.det_bound) < 1e-3 * max(1.0, c.det_cost)


def test_rho_at_places_rho_in_the_room_above_rho_min():
    from rtg.compare import rho_at
    from rtg.rtg import feasible_thresholds

    prior = {"a": 0.5, "b": 0.3, "c": 0.2}
    bmin = feasible_thresholds(prior)["beta_min"]
    assert rho_at(prior, 0.0) == pytest.approx(bmin)
    assert rho_at(prior, 1.0) == pytest.approx(0.999)
    assert rho_at(prior, 0.5) == pytest.approx(bmin + 0.5 * (1 - bmin))


def test_the_worst_value_cost_saturates_and_the_share_behind_it_does_not():
    """``worst_value_cost`` ties for both rows in every cell of both sweeps, and the reason is that the
    max saturates at cost(⊤) as soon as one value is fully suppressed.  It therefore cannot distinguish a
    mechanism that ruins one value from one that ruins most of them, and I read that tie as "randomization
    does not rescue the worst-off value" before checking.  ``worst_value_share`` is the count behind the
    max, and this pins the distinction: two mechanisms over the same lattice, equal ``worst_value_cost``,
    ten-fold different ``worst_value_share``.
    """
    from rtg.compare import gains
    from rtg.lattice import Lattice
    from rtg.rtg import Mechanism

    lat = Lattice.from_value_paths({f"v{i}": ["mid", "top"] for i in range(10)})
    prior = {f"v{i}": 0.1 for i in range(10)}

    # one value fully suppressed, nine released at "mid"
    one = Mechanism(q={f"v{i}": ({"top": 1.0} if i == 0 else {"mid": 1.0}) for i in range(10)},
                    lattice=lat, prior=prior)
    # every value fully suppressed
    allv = Mechanism(q={f"v{i}": {"top": 1.0} for i in range(10)}, lattice=lat, prior=prior)

    g_one, g_all = gains(one, lat, prior), gains(allv, lat, prior)

    # the max cannot tell them apart at all
    assert g_one["worst_value_cost"] == g_all["worst_value_cost"] == lat.cost[lat.top]
    # the share can, by a factor of ten
    assert g_one["worst_value_share"] == pytest.approx(0.1)
    assert g_all["worst_value_share"] == pytest.approx(1.0)
    # and so can the tail, which does not saturate
    assert g_one["cost_p90"] < g_all["cost_p90"]


def test_det_opt_lower_bounds_any_deterministic_baseline_only_at_its_own_posterior():
    """The claim the Tier A table rests on, stated correctly and checked numerically.

    I first wrote it as "Det-OPT dominates the classical class, so the RTG-vs-Det-OPT gap is a lower
    bound on the gap to ℓ-diversity, t-closeness and β-likeness".  That is false as stated.  ℓ-diversity
    constrains the number of distinct values in a group and says nothing about max P(v|r), so an
    ℓ-diversity partition can be *cheaper* than Det-OPT at the same ρ while giving a weaker guarantee —
    there is no domination at a shared ρ.

    What is true: a deterministic truthful mechanism b is a feasible point of Det-OPT's MILP at the
    threshold b itself achieves.  So cost(Det-OPT @ p(b)) ≤ cost(b), and chaining RTG's own matched
    comparison gives cost(RTG @ p(b)) ≤ cost(b).  The protocol is load-bearing: the bound holds at
    p(b) = b's own max posterior, never at an arbitrary ρ.
    """
    import random

    from rtg.baselines import optimal_deterministic_mechanism
    from rtg.lattice import Lattice
    from rtg.rtg import deterministic_mechanism, feasible_thresholds, solve_rtg

    lat = Lattice.from_tree({"any": {"A": ["a1", "a2", "a3"], "B": ["b1", "b2"], "C": ["c1", "c2", "c3"]}})
    rng = random.Random(7)
    checked = 0
    for trial in range(12):
        w = {v: rng.uniform(0.2, 3.0) for v in lat.values}
        tot = sum(w.values())
        prior = {v: x / tot for v, x in w.items()}
        bmin = feasible_thresholds(prior)["beta_min"]

        # an arbitrary deterministic truthful mechanism, standing in for a classical partition method
        g = {v: rng.choice(lat.ancestors(v, inclusive=True)) for v in lat.values}
        b = deterministic_mechanism(lat, prior, g, name="baseline")

        p_b = max(b.max_value_posterior(), bmin)          # the guarantee b actually delivers
        det = optimal_deterministic_mechanism(lat, prior, p_b)
        if getattr(det, "status", "") == "infeasible_fallback_top":
            continue
        rtg = solve_rtg(lat, prior, p_b)
        checked += 1

        assert det.expected_cost() <= b.expected_cost() + 1e-7, (
            f"trial {trial}: Det-OPT at p(b)={p_b:.4f} cost {det.expected_cost():.6f} must not exceed "
            f"the baseline it contains, {b.expected_cost():.6f}")
        assert rtg.expected_cost() <= b.expected_cost() + 1e-7, (
            f"trial {trial}: RTG at p(b) cost {rtg.expected_cost():.6f} > baseline {b.expected_cost():.6f}")
        assert det.max_value_posterior() <= p_b + 1e-7, "Det-OPT must honour the matched threshold"
    assert checked >= 8, f"only {checked} usable trials, the test is not exercising the bound"


def test_the_bound_can_fail_at_a_shared_rho_which_is_why_the_protocol_matches_posteriors():
    """The counterexample to the wrong version: a looser baseline beating Det-OPT at the same ρ.

    Searched rather than hand-built, because the point is that such a baseline exists at all — it is
    cheaper *and* leakier, so quoting it against Det-OPT at a shared ρ would understate RTG's gap
    while comparing two different guarantees.
    """
    import random

    from rtg.baselines import optimal_deterministic_mechanism
    from rtg.lattice import Lattice
    from rtg.rtg import deterministic_mechanism, feasible_thresholds

    lat = Lattice.from_tree({"any": {"A": ["a1", "a2", "a3"], "B": ["b1", "b2"], "C": ["c1", "c2", "c3"]}})
    rng = random.Random(11)
    found = None
    for _ in range(400):
        w = {v: rng.uniform(0.2, 3.0) for v in lat.values}
        tot = sum(w.values())
        prior = {v: x / tot for v, x in w.items()}
        bmin = feasible_thresholds(prior)["beta_min"]
        rho = bmin + 0.25 * (1.0 - bmin)
        det = optimal_deterministic_mechanism(lat, prior, rho)
        if getattr(det, "status", "") == "infeasible_fallback_top":
            continue
        g = {v: rng.choice(lat.ancestors(v, inclusive=True)) for v in lat.values}
        b = deterministic_mechanism(lat, prior, g, name="loose")
        if (b.expected_cost() < det.expected_cost() - 1e-6
                and b.max_value_posterior() > rho + 1e-6):
            found = (rho, det.expected_cost(), b.expected_cost(),
                     det.max_value_posterior(), b.max_value_posterior())
            break
    assert found is not None, "expected to find a cheaper-but-leakier deterministic mechanism"
    rho, c_det, c_b, p_det, p_b = found
    assert c_b < c_det and p_b > rho, (
        f"at rho={rho:.4f} the loose baseline costs {c_b:.4f} < Det-OPT {c_det:.4f} but leaks "
        f"{p_b:.4f} > {rho:.4f}; Det-OPT leaks {p_det:.4f}")


def test_capping_the_vulnerability_is_honoured_and_still_undercuts_det_opt():
    """M1: the LP can bound Σ_r max_v π(v)q(r|v), which the ρ guarantee does not.

    Measured defect this fixes: over the two ρ sweeps RTG loses to Det-OPT on Bayes vulnerability in 46 of
    82 certified cells, because max P(v|r) ≤ ρ constrains the adversary's worst case and leaves the average
    free.  ``build_lp_vuln`` caps the average too, and the test that matters is that capping it at Det-OPT's
    *own* level still leaves RTG cheaper — otherwise the fix would just trade one axis for the other.
    """
    from rtg.compare import rho_at, compare, gains
    from rtg.data.adult import adult_lattice, empirical_prior, load_adult
    from rtg.rtg import solve_rtg

    data = load_adult("data/adult/raw")
    lat = adult_lattice("education")
    pr = empirical_prior(data["education"], lat)

    c = compare(lat, pr, rho_at(pr, 0.35), family="education", time_limit=60.0)
    assert c.certified, "the reference row has to be a proven optimum for the cap to mean anything"
    det = gains(c.det_mech, lat, pr)

    m = solve_rtg(lat, pr, c.rho, vuln_cap=det["bayes_vulnerability"])
    assert m.status == "ok", f"the capped LP must stay feasible at Det-OPT's own V, got {m.status}"
    got = gains(m, lat, pr)

    assert got["bayes_vulnerability"] <= det["bayes_vulnerability"] + 1e-7, (
        f"cap violated: {got['bayes_vulnerability']:.6f} > {det['bayes_vulnerability']:.6f}")
    assert got["cost"] < det["cost"] - 1e-6, (
        f"capped RTG cost {got['cost']:.6f} must still beat Det-OPT {det['cost']:.6f}, else the cap "
        f"merely moves the loss from one axis to the other")
    assert m.max_value_posterior() <= c.rho + 1e-7, "the posterior bound must survive the extra rows"


def test_a_tight_vulnerability_cap_binds_rather_than_being_ignored():
    """A cap below what the unconstrained LP achieves must actually change the solution, or the rows are
    decorative.  Pushing it under the free optimum has to either bind or report infeasibility — never
    return the free optimum while claiming the cap held."""
    from rtg.compare import rho_at, gains
    from rtg.data.adult import adult_lattice, empirical_prior, load_adult
    from rtg.rtg import solve_rtg

    data = load_adult("data/adult/raw")
    lat = adult_lattice("education")
    pr = empirical_prior(data["education"], lat)
    rho = rho_at(pr, 0.35)

    free = solve_rtg(lat, pr, rho)
    v_free = gains(free, lat, pr)["bayes_vulnerability"]

    tight = solve_rtg(lat, pr, rho, vuln_cap=0.8 * v_free)
    if tight.status == "ok":
        g = gains(tight, lat, pr)
        assert g["bayes_vulnerability"] <= 0.8 * v_free + 1e-7, "cap claimed but not met"
        assert g["cost"] >= gains(free, lat, pr)["cost"] - 1e-9, (
            "a binding cap cannot make the objective better than the unconstrained optimum")
    else:
        assert tight.status == "infeasible_fallback_top"


def test_a_deterministic_mechanism_reaches_the_vulnerability_floor_only_by_saying_nothing():
    """The qualitative separation, which is *not* an integrality gap.

    Bayes vulnerability obeys V = Σ_r max_v π(v)q(r|v) ≥ Σ_r π(v*)q(r|v*) = π(v*) = ρ_min for every
    mechanism, so ρ_min is a floor nothing can beat.  For a deterministic g the floor is only attainable
    by collapsing: V(g) = Σ_r max_{v ∈ g⁻¹(r)} π(v), and with two or more non-empty groups that sum is at
    least π(v*) plus the heaviest value of another group, hence strictly above ρ_min.  So

        deterministic and V = ρ_min  ⟺  one group  ⟺  g ≡ ⊤  ⟺  zero bits released.

    RTG has no such implication.  Capping V at ρ_min exactly (``experiments/vuln_floor.py``, not the
    bisection in ``rtg_frontier``, whose 5e-5 resolution cannot settle this) is feasible in 28 of 28 Adult
    cells, and in 23 of them the mechanism still releases information — 21 of those above 0.01 bits, up to
    0.455.  This test pins both halves — the floor is universal, and determinism pays for it in bits.
    """
    import itertools
    import random

    from rtg.compare import gains
    from rtg.lattice import Lattice
    from rtg.rtg import deterministic_mechanism, feasible_thresholds, solve_rtg

    lat = Lattice.from_tree({"any": {"A": ["a1", "a2"], "B": ["b1", "b2"]}})
    rng = random.Random(3)
    for _ in range(6):
        w = {v: rng.uniform(0.3, 2.0) for v in lat.values}
        tot = sum(w.values())
        prior = {v: x / tot for v, x in w.items()}
        bmin = feasible_thresholds(prior)["beta_min"]

        # enumerate every deterministic truthful mechanism on this small lattice
        choices = [lat.ancestors(v, inclusive=True) for v in lat.values]
        at_floor_and_informative = []
        for combo in itertools.product(*choices):
            g = dict(zip(lat.values, combo))
            m = deterministic_mechanism(lat, prior, g)
            gg = gains(m, lat, prior)
            v = gg["bayes_vulnerability"]
            assert v >= bmin - 1e-9, f"V={v:.6f} below the floor rho_min={bmin:.6f}"
            if abs(v - bmin) < 1e-9:
                # at the floor: the partition must be the single group {⊤}, so nothing is released
                assert len(set(g.values())) == 1 and set(g.values()) == {lat.top}, (
                    f"a non-trivial deterministic mechanism {g} reached the floor")
                assert gg["mutual_information"] < 1e-9
            if abs(v - bmin) < 1e-9 and gg["mutual_information"] > 1e-9:
                at_floor_and_informative.append(g)
        assert not at_floor_and_informative, (
            f"determinism cannot be at the floor and informative: {at_floor_and_informative}")

    # and RTG can be, which is the separation; a prior skewed enough that ρ_min leaves room
    prior = {"a1": 0.40, "a2": 0.30, "b1": 0.20, "b2": 0.10}
    bmin = feasible_thresholds(prior)["beta_min"]
    m = solve_rtg(lat, prior, min(0.999, bmin + 0.5 * (1 - bmin)), vuln_cap=bmin)
    assert m.status == "ok", "the floor must be attainable by a randomized mechanism"
    g = gains(m, lat, prior)
    assert g["bayes_vulnerability"] <= bmin + 1e-7, f"cap at the floor not met: {g['bayes_vulnerability']}"
    assert g["mutual_information"] > 1e-6, (
        "the whole point is that RTG is at the floor *and* says something; got "
        f"{g['mutual_information']:.2e} bits")
