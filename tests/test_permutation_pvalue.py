"""Exact multiset-orbit permutation p-values for three-tier peer cohorts."""

from __future__ import annotations

import math

import pytest

from p_accept.sanity import compute_peer_alignment


def test_three_tier_perfect_order_uses_exact_multiset_orbits() -> None:
    tiers = ["oral"] * 3 + ["spotlight"] * 3 + ["poster"] * 4
    peers = [
        {"paper_id": f"p{i}", "tier": tier, "blind_score": float(10 - i)}
        for i, tier in enumerate(tiers)
    ]
    al = compute_peer_alignment(peers)
    n_orbits = math.factorial(10) // (math.factorial(3) * math.factorial(3) * math.factorial(4))
    assert n_orbits == 4200
    assert al["concordance"] == 1.0
    assert al["exact_permutation"] is True
    assert al["n_permutations_evaluated"] == n_orbits
    assert al["p_value_upper"] == pytest.approx(1.0 / n_orbits, abs=1e-6)
    assert al["p_value_lower"] == 1.0
