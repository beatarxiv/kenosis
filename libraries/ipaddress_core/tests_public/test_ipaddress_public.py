"""Public unit test suite for ipaddress_core (zero stdlib ipaddress imports)."""

from __future__ import annotations

import pytest


# ---------------------------------------------------------------------------
# Constants, exceptions, and packed integer helpers
# ---------------------------------------------------------------------------


def test_constants_and_exception_hierarchy(mod):
    assert mod.IPV4LENGTH == 32
    assert mod.IPV6LENGTH == 128
    assert issubclass(mod.AddressValueError, ValueError)
    assert issubclass(mod.NetmaskValueError, ValueError)


def test_v4_and_v6_int_to_packed(mod):
    assert mod.v4_int_to_packed(0) == b"\x00\x00\x00\x00"
    assert mod.v4_int_to_packed(0xC0000201) == b"\xc0\x00\x02\x01"
    assert mod.v4_int_to_packed((1 << 32) - 1) == b"\xff\xff\xff\xff"
    assert mod.v6_int_to_packed(0) == b"\x00" * 16
    assert mod.v6_int_to_packed(1) == b"\x00" * 15 + b"\x01"
    with pytest.raises(ValueError):
        mod.v4_int_to_packed(-1)
    with pytest.raises(ValueError):
        mod.v4_int_to_packed(1 << 32)
    with pytest.raises(ValueError):
        mod.v6_int_to_packed(-1)
    with pytest.raises(ValueError):
        mod.v6_int_to_packed(1 << 128)


# ---------------------------------------------------------------------------
# IPv4Address construction, representation, flags, arithmetic, and errors
# ---------------------------------------------------------------------------


def test_ipv4_address_construction_forms(mod):
    a_str = mod.IPv4Address("192.0.2.1")
    a_int = mod.IPv4Address(0xC0000201)
    a_bytes = mod.IPv4Address(b"\xc0\x00\x02\x01")
    a_copy = mod.IPv4Address(a_str)
    assert a_str == a_int == a_bytes == a_copy
    assert hash(a_str) == hash(a_int) == hash(a_bytes)
    assert str(a_str) == "192.0.2.1"
    assert repr(a_str) == "IPv4Address('192.0.2.1')"
    assert int(a_str) == 0xC0000201
    assert a_str.packed == b"\xc0\x00\x02\x01"
    assert a_str.version == 4
    assert a_str.max_prefixlen == 32


def test_ipv4_address_representations(mod):
    a = mod.IPv4Address("192.0.2.1")
    assert a.exploded == "192.0.2.1"
    assert a.compressed == "192.0.2.1"
    assert a.reverse_pointer == "1.2.0.192.in-addr.arpa"
    assert a.ipv6_mapped == mod.IPv6Address("::ffff:192.0.2.1")


@pytest.mark.parametrize(
    "addr,expected",
    [
        ("0.0.0.0", {"is_unspecified": True, "is_private": True, "is_global": False}),
        ("10.0.0.1", {"is_private": True, "is_global": False, "is_loopback": False}),
        ("100.64.0.1", {"is_private": False, "is_global": False}),
        ("127.0.0.1", {"is_loopback": True, "is_private": True, "is_global": False}),
        ("169.254.1.2", {"is_link_local": True, "is_private": True, "is_global": False}),
        ("172.16.0.1", {"is_private": True, "is_global": False}),
        ("192.168.1.1", {"is_private": True, "is_global": False}),
        ("192.0.0.9", {"is_private": False, "is_global": True}),
        ("224.0.0.1", {"is_multicast": True, "is_global": True}),
        ("240.0.0.1", {"is_reserved": True, "is_private": True, "is_global": False}),
        ("8.8.8.8", {"is_global": True, "is_private": False, "is_multicast": False}),
    ],
)
def test_ipv4_address_classification_flags(mod, addr, expected):
    a = mod.IPv4Address(addr)
    for attr, val in expected.items():
        assert getattr(a, attr) is val


@pytest.mark.parametrize(
    "bad",
    [
        "",
        "1.2.3",
        "1.2.3.4.5",
        "256.0.0.1",
        "01.2.3.4",
        "1.02.3.4",
        "1.2.3.4/24",
        "-1.2.3.4",
        "1.2.3.a",
        -1,
        1 << 32,
        b"\x01\x02\x03",
        b"\x01\x02\x03\x04\x05",
    ],
)
def test_ipv4_address_invalid_inputs(mod, bad):
    with pytest.raises(mod.AddressValueError):
        mod.IPv4Address(bad)


def test_ipv4_address_arithmetic_and_ordering(mod):
    a = mod.IPv4Address("192.0.2.10")
    assert a + 5 == mod.IPv4Address("192.0.2.15")
    assert a - 10 == mod.IPv4Address("192.0.2.0")
    assert mod.IPv4Address("192.0.2.1") < mod.IPv4Address("192.0.2.2")
    assert mod.IPv4Address("192.0.2.2") >= mod.IPv4Address("192.0.2.2")
    with pytest.raises(mod.AddressValueError):
        _ = mod.IPv4Address("255.255.255.255") + 1
    with pytest.raises(mod.AddressValueError):
        _ = mod.IPv4Address("0.0.0.0") - 1
    with pytest.raises(TypeError):
        _ = a + "1"


def test_ipv4_address_formatting(mod):
    a = mod.IPv4Address("192.0.2.1")
    assert format(a, "") == "192.0.2.1"
    assert format(a, "s") == "192.0.2.1"
    assert format(a, "x") == "c0000201"
    assert format(a, "#X") == "0XC0000201"
    assert format(a, "_x") == "c000_0201"
    assert format(a, "#_b") == "0b1100_0000_0000_0000_0000_0010_0000_0001"
    assert format(a, "n") == "11000000000000000000001000000001"
    with pytest.raises(TypeError):
        format(a, "d")


# ---------------------------------------------------------------------------
# IPv6Address construction, compression, scope_id, flags, and errors
# ---------------------------------------------------------------------------


def test_ipv6_address_construction_and_compression(mod):
    a = mod.IPv6Address("2001:0db8:0000:0000:0000:ff00:0042:8329")
    assert str(a) == "2001:db8::ff00:42:8329"
    assert a.compressed == "2001:db8::ff00:42:8329"
    assert a.exploded == "2001:0db8:0000:0000:0000:ff00:0042:8329"
    assert repr(a) == "IPv6Address('2001:db8::ff00:42:8329')"
    assert a.version == 6
    assert a.max_prefixlen == 128
    assert mod.IPv6Address(int(a)) == a
    assert mod.IPv6Address(a.packed) == a
    # Longest zero run wins; leftmost tie breaks in favor of left
    assert str(mod.IPv6Address("1:0:0:2:0:0:0:3")) == "1:0:0:2::3"
    assert str(mod.IPv6Address("0:0:1:0:0:2:0:0")) == "::1:0:0:2:0:0"
    assert str(mod.IPv6Address("1:0:2:0:3:0:4:0")) == "1:0:2:0:3:0:4:0"


def test_ipv6_address_reverse_pointer_and_embedded(mod):
    assert (
        mod.IPv6Address("2001:db8::1").reverse_pointer
        == "1.0.0.0.0.0.0.0.0.0.0.0.0.0.0.0.0.0.0.0.0.0.0.0.8.b.d.0.1.0.0.2.ip6.arpa"
    )
    mapped = mod.IPv6Address("::ffff:192.0.2.1")
    assert mapped.ipv4_mapped == mod.IPv4Address("192.0.2.1")
    assert mod.IPv6Address("2001:db8::1").ipv4_mapped is None

    s2f = mod.IPv6Address("2002:c000:0201::1")
    assert s2f.sixtofour == mod.IPv4Address("192.0.2.1")
    assert mod.IPv6Address("2001:db8::1").sixtofour is None

    teredo = mod.IPv6Address("2001:0000:4136:e378:8000:63bf:3fff:fdd2")
    assert teredo.teredo == (mod.IPv4Address("65.54.227.120"), mod.IPv4Address("192.0.2.45"))
    assert mod.IPv6Address("2001:db8::1").teredo is None


def test_ipv6_address_scope_id(mod):
    a1 = mod.IPv6Address("fe80::1%eth0")
    a2 = mod.IPv6Address("fe80::1%eth0")
    a3 = mod.IPv6Address("fe80::1%eth1")
    a_plain = mod.IPv6Address("fe80::1")
    assert a1.scope_id == "eth0"
    assert a_plain.scope_id is None
    assert str(a1) == "fe80::1%eth0"
    assert a1 == a2
    assert hash(a1) == hash(a2)
    assert a1 != a3
    assert a1 != a_plain
    assert mod.IPv6Address(a1) == a1
    assert mod.IPv6Address(a1).scope_id == "eth0"


@pytest.mark.parametrize(
    "addr,expected",
    [
        ("::", {"is_unspecified": True, "is_private": True, "is_global": False}),
        ("::1", {"is_loopback": True, "is_private": True, "is_global": False}),
        ("fe80::1", {"is_link_local": True, "is_private": True, "is_global": False}),
        ("fec0::1", {"is_site_local": True, "is_private": False, "is_global": True}),
        ("fc00::1", {"is_private": True, "is_global": False}),
        ("ff02::1", {"is_multicast": True}),
        ("2001:db8::1", {"is_private": True, "is_global": False}),
        ("2606:4700:4700::1111", {"is_global": True, "is_private": False}),
        ("::ffff:10.0.0.1", {"is_private": True, "is_global": False}),
        ("::ffff:8.8.8.8", {"is_private": False, "is_global": True}),
        ("::ffff:127.0.0.1", {"is_loopback": True, "is_private": True}),
    ],
)
def test_ipv6_address_classification_flags(mod, addr, expected):
    a = mod.IPv6Address(addr)
    for attr, val in expected.items():
        assert getattr(a, attr) is val


@pytest.mark.parametrize(
    "bad",
    [
        "",
        ":::",
        "1::2::3",
        ":1:2:3:4:5:6:7",
        "1:2:3:4:5:6:7:",
        "1:2:3:4:5:6:7:8:9",
        "1:2:3:4:5:6:7",
        "1:2:3:4:5:6:7:gggg",
        "12345::1",
        "::1%",
        "::1%a%b",
        "::1/64",
        -1,
        1 << 128,
        b"\x00" * 15,
        b"\x00" * 17,
    ],
)
def test_ipv6_address_invalid_inputs(mod, bad):
    with pytest.raises(mod.AddressValueError):
        mod.IPv6Address(bad)


def test_ipv6_address_formatting_and_cross_version_compare(mod):
    a = mod.IPv6Address("2001:db8::1")
    assert format(a, "x") == "20010db8000000000000000000000001"
    assert format(a, "n") == "20010db8000000000000000000000001"
    assert format(a, "_x") == "2001_0db8_0000_0000_0000_0000_0000_0001"
    assert format(a, "#X").startswith("0X20010DB8")
    assert mod.IPv4Address("0.0.0.0") != mod.IPv6Address("::")
    with pytest.raises(TypeError):
        _ = mod.IPv4Address("0.0.0.0") < mod.IPv6Address("::")


# ---------------------------------------------------------------------------
# IPv4Network and IPv6Network
# ---------------------------------------------------------------------------


def test_ipv4_network_parsing_and_properties(mod):
    n = mod.IPv4Network("192.0.2.0/24")
    assert n == mod.IPv4Network("192.0.2.0/255.255.255.0")
    assert n == mod.IPv4Network("192.0.2.0/0.0.0.255")
    assert n == mod.IPv4Network(("192.0.2.0", 24))
    assert n == mod.IPv4Network((0xC0000200, 24))
    assert n == mod.IPv4Network((b"\xc0\x00\x02\x00", 24))
    assert hash(n) == hash(mod.IPv4Network(("192.0.2.0", "255.255.255.0")))
    assert str(n) == "192.0.2.0/24"
    assert n.network_address == mod.IPv4Address("192.0.2.0")
    assert n.broadcast_address == mod.IPv4Address("192.0.2.255")
    assert n.netmask == mod.IPv4Address("255.255.255.0")
    assert n.hostmask == mod.IPv4Address("0.0.0.255")
    assert n.prefixlen == 24
    assert n.num_addresses == 256
    assert n.with_prefixlen == "192.0.2.0/24"
    assert n.with_netmask == "192.0.2.0/255.255.255.0"
    assert n.with_hostmask == "192.0.2.0/0.0.0.255"


def test_ipv4_network_strict_and_errors(mod):
    with pytest.raises(ValueError):
        mod.IPv4Network("192.0.2.5/24", strict=True)
    n = mod.IPv4Network("192.0.2.5/24", strict=False)
    assert str(n) == "192.0.2.0/24"
    for bad in ("192.0.2.0/33", "192.0.2.0/-1", "192.0.2.0/255.0.255.0", "192.0.2.0/abc"):
        with pytest.raises(mod.NetmaskValueError):
            mod.IPv4Network(bad)
    with pytest.raises(mod.AddressValueError):
        mod.IPv4Network("192.0.2.0/24/8")


def test_ipv6_network_parsing_and_errors(mod):
    n = mod.IPv6Network("2001:db8::/32")
    assert n == mod.IPv6Network(("2001:db8::", 32))
    assert n == mod.IPv6Network(("2001:db8::", "32"))
    assert n.network_address == mod.IPv6Address("2001:db8::")
    assert n.broadcast_address == mod.IPv6Address("2001:db8:ffff:ffff:ffff:ffff:ffff:ffff")
    assert n.prefixlen == 32
    assert n.num_addresses == 1 << 96
    assert n.is_private is True
    assert n.is_global is False
    with pytest.raises(ValueError):
        mod.IPv6Network("2001:db8::1/32", strict=True)
    assert mod.IPv6Network("2001:db8::1/32", strict=False) == n
    for bad in ("2001:db8::/129", "2001:db8::/-1", "2001:db8::/ffff::"):
        with pytest.raises(mod.NetmaskValueError):
            mod.IPv6Network(bad)
    with pytest.raises(mod.AddressValueError):
        mod.IPv6Network("2001:db8::/64/32")


def test_network_iteration_hosts_and_indexing(mod):
    n30 = mod.IPv4Network("192.0.2.0/30")
    assert [str(a) for a in n30] == ["192.0.2.0", "192.0.2.1", "192.0.2.2", "192.0.2.3"]
    assert [str(a) for a in n30.hosts()] == ["192.0.2.1", "192.0.2.2"]
    assert n30[0] == mod.IPv4Address("192.0.2.0")
    assert n30[-1] == mod.IPv4Address("192.0.2.3")
    with pytest.raises(IndexError):
        _ = n30[4]
    with pytest.raises(IndexError):
        _ = n30[-5]

    # /31 and /32 special host rules
    assert [str(a) for a in mod.IPv4Network("192.0.2.0/31").hosts()] == ["192.0.2.0", "192.0.2.1"]
    assert [str(a) for a in mod.IPv4Network("192.0.2.1/32").hosts()] == ["192.0.2.1"]

    # IPv6 /126, /127, /128 host rules
    n126 = mod.IPv6Network("2001:db8::/126")
    assert [str(a) for a in n126.hosts()] == ["2001:db8::1", "2001:db8::2", "2001:db8::3"]
    assert [str(a) for a in mod.IPv6Network("2001:db8::/127").hosts()] == ["2001:db8::", "2001:db8::1"]
    assert [str(a) for a in mod.IPv6Network("2001:db8::1/128").hosts()] == ["2001:db8::1"]


def test_network_containment_overlaps_and_relations(mod):
    net = mod.IPv4Network("192.0.2.0/24")
    sub1 = mod.IPv4Network("192.0.2.0/25")
    sub2 = mod.IPv4Network("192.0.2.128/25")
    other = mod.IPv4Network("192.0.3.0/24")
    v6 = mod.IPv6Network("2001:db8::/32")

    assert mod.IPv4Address("192.0.2.42") in net
    assert mod.IPv4Address("192.0.3.1") not in net
    assert mod.IPv6Address("::1") not in mod.IPv4Network("0.0.0.0/0")
    assert sub1 not in net  # networks are not elements of networks

    assert net.overlaps(sub2) is True
    assert sub1.overlaps(sub2) is False
    assert sub2.subnet_of(net) is True
    assert net.supernet_of(sub2) is True
    assert other.subnet_of(net) is False
    assert net.compare_networks(sub1) == -1
    assert net < sub1

    with pytest.raises(TypeError):
        net.subnet_of(v6)
    with pytest.raises(TypeError):
        net.supernet_of(v6)
    with pytest.raises(TypeError):
        net.compare_networks(v6)
    with pytest.raises(TypeError):
        _ = net < v6


def test_network_classification_flags(mod):
    assert mod.IPv4Network("192.168.0.0/16").is_private is True
    assert mod.IPv4Network("192.168.0.0/16").is_global is False
    assert mod.IPv4Network("100.64.0.0/10").is_private is False
    assert mod.IPv4Network("100.64.0.0/10").is_global is False
    assert mod.IPv4Network("8.8.8.0/24").is_global is True
    assert mod.IPv4Network("224.0.0.0/4").is_multicast is True
    assert mod.IPv6Network("fec0::/10").is_site_local is True
    assert mod.IPv6Network("fe80::/10").is_link_local is True


def test_factory_functions(mod):
    assert mod.ip_address("192.0.2.1") == mod.IPv4Address("192.0.2.1")
    assert mod.ip_address("2001:db8::1") == mod.IPv6Address("2001:db8::1")
    assert mod.ip_address(0) == mod.IPv4Address("0.0.0.0")
    assert mod.ip_address(1 << 32) == mod.IPv6Address("::1:0:0")
    assert mod.ip_address(b"\x01\x02\x03\x04") == mod.IPv4Address("1.2.3.4")
    assert mod.ip_address(b"\x00" * 16) == mod.IPv6Address("::")
    with pytest.raises(ValueError):
        mod.ip_address("not-an-ip")

    assert mod.ip_network("192.0.2.0/24") == mod.IPv4Network("192.0.2.0/24")
    assert mod.ip_network("192.0.2.5/24", strict=False) == mod.IPv4Network("192.0.2.0/24")
    assert mod.ip_network("2001:db8::/32") == mod.IPv6Network("2001:db8::/32")
    with pytest.raises(ValueError):
        mod.ip_network("192.0.2.5/24", strict=True)
    with pytest.raises(ValueError):
        mod.ip_network("bad/network")
