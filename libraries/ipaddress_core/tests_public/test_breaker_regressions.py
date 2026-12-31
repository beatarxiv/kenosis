"""Breaker-submitted regression tests for ipaddress_core.

Do not edit by hand; new verified counterexamples are appended automatically by
`python3 -m kolmolib break ipaddress_core <candidate_id> <counterexample.py>`.
"""

from __future__ import annotations

import pytest


# --- Breaker regression reg001 | target=gen1_clean | agent=opus-review | mode=functional | 2026-12-30T00:00:00Z ---
def test_reg001_ipv6_network_scoped_exploded_and_reverse_pointer_raise(mod):
    net = mod.IPv6Network("fe80::1%eth0")
    assert net.compressed == "fe80::1%eth0/128"
    with pytest.raises(mod.AddressValueError):
        _ = net.exploded
    with pytest.raises(mod.AddressValueError):
        _ = net.reverse_pointer
    nonstrict = mod.IPv6Network("fe80::1%eth0/64", strict=False)
    assert nonstrict.exploded == "fe80:0000:0000:0000:0000:0000:0000:0000/64"
