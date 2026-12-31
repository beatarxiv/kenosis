"""Compressed ipaddress core API (gen1_clean) — zero ipaddress imports.

Implements IPV4LENGTH, IPV6LENGTH, AddressValueError, NetmaskValueError,
ip_address, ip_network, v4_int_to_packed, v6_int_to_packed,
IPv4Address, IPv6Address, IPv4Network, and IPv6Network.
"""

import functools

IPV4LENGTH = 32
IPV6LENGTH = 128


class AddressValueError(ValueError):
    """A Value Error related to the address."""


class NetmaskValueError(ValueError):
    """A Value Error related to the netmask."""


def _dispatch_v4_v6(cls4, cls6, address, *extra, label='address'):
    for cls in (cls4, cls6):
        try:
            return cls(address, *extra)
        except (AddressValueError, NetmaskValueError):
            pass
    raise ValueError(f'{address!r} does not appear to be an IPv4 or IPv6 {label}')


def _check_version(a, b):
    if a._version != b._version:
        raise TypeError(f'{a} and {b} are not of the same version')


def _int_to_packed(address, nbytes, ver):
    try:
        return address.to_bytes(nbytes)
    except OverflowError:
        raise ValueError(f'Address negative or too large for IPv{ver}')


def ip_address(address):
    return _dispatch_v4_v6(IPv4Address, IPv6Address, address, label='address')


def ip_network(address, strict=True):
    return _dispatch_v4_v6(IPv4Network, IPv6Network, address, strict, label='network')


def v4_int_to_packed(address):
    return _int_to_packed(address, 4, 4)


def v6_int_to_packed(address):
    return _int_to_packed(address, 16, 6)


def _split_optional_netmask(address):
    addr = str(address).split('/')
    if len(addr) > 2:
        raise AddressValueError(f"Only one '/' permitted in {address!r}")
    return addr


def _count_righthand_zero_bits(number, bits):
    if number == 0:
        return bits
    return min(bits, (~number & (number - 1)).bit_length())


def _nets(cls, *cidrs):
    return [cls(c) for c in cidrs]


def _net_flag(prop):
    fn = prop.fget
    return property(lambda self: fn(self.network_address) and fn(self.broadcast_address))


class _IPAddressBase:
    __slots__ = ()

    @property
    def exploded(self):
        return self._explode_shorthand_ip_string()

    @property
    def compressed(self):
        return str(self)

    @property
    def reverse_pointer(self):
        return self._reverse_pointer()

    @property
    def max_prefixlen(self):
        return self._max_prefixlen

    @property
    def version(self):
        return self._version

    def __repr__(self):
        return f'{self.__class__.__name__}({str(self)!r})' 

    def _check_int_address(self, address):
        if not (0 <= address <= self._ALL_ONES):
            raise AddressValueError(f'{address} is not permitted as an IPv{self._version} address')

    def _check_packed_address(self, address, expected_len):
        if len(address) != expected_len:
            raise AddressValueError(f'{address!r} (len {len(address)} != {expected_len}) is invalid for IPv{self._version}')

    @classmethod
    def _ip_int_from_prefix(cls, prefixlen):
        return cls._ALL_ONES ^ (cls._ALL_ONES >> prefixlen)

    @classmethod
    def _prefix_from_ip_int(cls, ip_int):
        tz = _count_righthand_zero_bits(ip_int, cls._max_prefixlen)
        prefixlen = cls._max_prefixlen - tz
        if (ip_int >> tz) != (1 << prefixlen) - 1:
            raise ValueError(f'Netmask pattern {ip_int.to_bytes(cls._max_prefixlen // 8)!r} mixes zeroes & ones')
        return prefixlen

    @classmethod
    def _report_invalid_netmask(cls, netmask_str):
        raise NetmaskValueError(f'{netmask_str!r} is not a valid netmask') from None

    @classmethod
    def _prefix_from_prefix_string(cls, s):
        if not (s.isascii() and s.isdigit()):
            cls._report_invalid_netmask(s)
        prefixlen = int(s)
        if not (0 <= prefixlen <= cls._max_prefixlen):
            cls._report_invalid_netmask(s)
        return prefixlen

    @classmethod
    def _prefix_from_ip_string(cls, ip_str):
        try:
            ip_int = cls._ip_int_from_string(ip_str)
        except AddressValueError:
            cls._report_invalid_netmask(ip_str)
        for candidate in (ip_int, ip_int ^ cls._ALL_ONES):
            try:
                return cls._prefix_from_ip_int(candidate)
            except ValueError:
                pass
        cls._report_invalid_netmask(ip_str)

    @classmethod
    def _make_netmask(cls, arg):
        if arg not in cls._netmask_cache:
            if isinstance(arg, int):
                prefixlen = arg
                if not (0 <= prefixlen <= cls._max_prefixlen):
                    cls._report_invalid_netmask(prefixlen)
            else:
                try:
                    prefixlen = cls._prefix_from_prefix_string(arg)
                except NetmaskValueError:
                    if not cls._allow_ip_mask:
                        raise
                    prefixlen = cls._prefix_from_ip_string(arg)
            netmask = cls._address_class(cls._ip_int_from_prefix(prefixlen))
            cls._netmask_cache[arg] = netmask, prefixlen
        return cls._netmask_cache[arg]

    @classmethod
    def _split_addr_prefix(cls, address):
        if isinstance(address, (bytes, int)):
            return address, cls._max_prefixlen

        if not isinstance(address, tuple):
            address = _split_optional_netmask(address)

        if len(address) > 1:
            return address
        return address[0], cls._max_prefixlen

    def __reduce__(self):
        return self.__class__, (str(self),)


@functools.total_ordering
class _BaseAddress(_IPAddressBase):
    __slots__ = ()

    def __int__(self):
        return self._ip

    def __eq__(self, other):
        try:
            return (self._ip == other._ip
                    and self._version == other._version)
        except AttributeError:
            return NotImplemented

    def _init_ip(self, address):
        if isinstance(address, int):
            self._check_int_address(address)
            return address
        if isinstance(address, bytes):
            self._check_packed_address(address, self._max_prefixlen // 8)
            return int.from_bytes(address, 'big')
        return None

    ipv4_mapped = None

    @property
    def packed(self):
        return _int_to_packed(self._ip, self._max_prefixlen // 8, self._version)

    @property
    def is_multicast(self):
        return v4.is_multicast if (v4 := self.ipv4_mapped) is not None else self in self._constants._multicast_network

    @property
    def is_reserved(self):
        return v4.is_reserved if (v4 := self.ipv4_mapped) is not None else any(self in n for n in self._constants._reserved_networks)

    @property
    def is_link_local(self):
        return v4.is_link_local if (v4 := self.ipv4_mapped) is not None else self in self._constants._linklocal_network

    @property
    def is_unspecified(self):
        return v4.is_unspecified if (v4 := self.ipv4_mapped) is not None else self._ip == 0

    @property
    def is_loopback(self):
        return v4.is_loopback if (v4 := self.ipv4_mapped) is not None else self in self._constants._loopback_network

    @property
    @functools.lru_cache(16)
    def is_private(self):
        if (v4 := self.ipv4_mapped) is not None:
            return v4.is_private
        c = self._constants
        return (
            any(self in n for n in c._private_networks)
            and all(self not in n for n in c._private_networks_exceptions)
        )

    @property
    def is_global(self):
        if (v4 := self.ipv4_mapped) is not None:
            return v4.is_global
        pub = self._constants._public_network
        return (pub is None or self not in pub) and not self.is_private

    def __lt__(self, other):
        if not isinstance(other, _BaseAddress):
            return NotImplemented
        _check_version(self, other)
        return self._ip < other._ip

    def _shift(self, delta):
        return self.__class__(self._ip + delta) if isinstance(delta, int) else NotImplemented

    def __add__(self, other):
        return self._shift(other)

    def __sub__(self, other):
        return self._shift(-other) if isinstance(other, int) else NotImplemented



    def __str__(self):
        return str(self._string_from_ip_int(self._ip))

    def __hash__(self):
        return hash(hex(int(self._ip)))

    def _get_address_key(self):
        return (self._version, self)

    def __reduce__(self):
        return self.__class__, (self._ip,)

    def __format__(self, fmt):
        if not fmt or fmt[-1] == 's':
            return format(str(self), fmt)
        rest, fmt_base = fmt[:-1], fmt[-1]
        if fmt_base not in 'xbnX' or rest not in ('', '#', '_', '#_'):
            return super().__format__(fmt)
        if fmt_base == 'n':
            fmt_base = 'b' if self._version == 4 else 'x'
        padlen = self._max_prefixlen if fmt_base == 'b' else self._max_prefixlen // 4
        grp = '_' if '_' in rest else ''
        alt = '#' if '#' in rest else ''
        if grp:
            padlen += padlen // 4 - 1
        if alt:
            padlen += 2
        return format(self._ip, f'{alt}0{padlen}{grp}{fmt_base}')


@functools.total_ordering
class _BaseNetwork(_IPAddressBase):

    def __init__(self, address, strict=True):
        addr, mask = self._split_addr_prefix(address)
        cls_addr = self._address_class
        self.network_address = cls_addr(addr)
        self.netmask, self._prefixlen = self._make_netmask(mask)
        packed = int(self.network_address)
        if packed & int(self.netmask) != packed:
            if strict:
                raise ValueError('%s has host bits set' % self)
            self.network_address = cls_addr(packed & int(self.netmask))
        if self._prefixlen == self._max_prefixlen - 1:
            self.hosts = self.__iter__
        elif self._prefixlen == self._max_prefixlen:
            self.hosts = lambda: iter((self.network_address,))

    def _bounds(self):
        return int(self.network_address), int(self.broadcast_address)

    def _iter_range(self, start, stop):
        cls = self._address_class
        for x in range(start, stop):
            yield cls(x)

    def __str__(self):
        return f'{self.network_address}/{self._prefixlen}'

    def hosts(self):
        lo, hi = self._bounds()
        return self._iter_range(lo + 1, hi)

    def __iter__(self):
        lo, hi = self._bounds()
        return self._iter_range(lo, hi + 1)

    def __getitem__(self, n):
        lo, hi = self._bounds()
        target = lo + n if n >= 0 else hi + n + 1
        if not (lo <= target <= hi):
            raise IndexError('address out of range')
        return self._address_class(target)

    def __lt__(self, other):
        if not isinstance(other, _BaseNetwork):
            return NotImplemented
        _check_version(self, other)
        return (self.network_address, self.netmask) < (other.network_address, other.netmask)

    def __eq__(self, other):
        try:
            return (self._version == other._version and
                    self.network_address == other.network_address and
                    int(self.netmask) == int(other.netmask))
        except AttributeError:
            return NotImplemented

    def __hash__(self):
        return hash((int(self.network_address), int(self.netmask)))

    def __contains__(self, other):
        if self._version != other._version:
            return False
        if isinstance(other, _BaseNetwork):
            return False
        else:
            return other._ip & self.netmask._ip == self.network_address._ip

    def overlaps(self, other):
        return (
            self.network_address in other
            or self.broadcast_address in other
            or other.network_address in self
            or other.broadcast_address in self
        )

    @functools.cached_property
    def broadcast_address(self):
        return self._address_class(int(self.network_address) |
                                   int(self.hostmask))

    @functools.cached_property
    def hostmask(self):
        return self._address_class(int(self.netmask) ^ self._ALL_ONES)

    with_prefixlen = property(__str__)

    @property
    def with_netmask(self):
        return f'{self.network_address}/{self.netmask}'

    @property
    def with_hostmask(self):
        return f'{self.network_address}/{self.hostmask}'

    @property
    def num_addresses(self):
        lo, hi = self._bounds()
        return hi - lo + 1

    @property
    def _address_class(self):
        msg = '%200s has no associated address class' % (type(self),)
        raise NotImplementedError(msg)

    @property
    def prefixlen(self):
        return self._prefixlen

    def compare_networks(self, other):
        _check_version(self, other)
        a = (self.network_address, self.netmask)
        b = (other.network_address, other.netmask)
        return (a > b) - (a < b)

    def _get_networks_key(self):
        return (self._version, self.network_address, self.netmask)

    @staticmethod
    def _is_subnet_of(a, b):
        try:
            _check_version(a, b)
            return (b.network_address <= a.network_address and
                    b.broadcast_address >= a.broadcast_address)
        except AttributeError:
            raise TypeError(f"Unable to test subnet containment between {a} and {b}")

    def subnet_of(self, other):
        return self._is_subnet_of(self, other)

    def supernet_of(self, other):
        return self._is_subnet_of(other, self)

    def _within(self, net):
        return self.network_address in net and self.broadcast_address in net

    is_multicast = _net_flag(_BaseAddress.is_multicast)
    is_reserved = _net_flag(_BaseAddress.is_reserved)
    is_link_local = _net_flag(_BaseAddress.is_link_local)
    is_unspecified = _net_flag(_BaseAddress.is_unspecified)
    is_loopback = _net_flag(_BaseAddress.is_loopback)

    @property
    def is_private(self):
        c = self._constants
        lo, hi = self.network_address, self.broadcast_address
        return (
            any(lo in n and hi in n for n in c._private_networks)
            and all(lo not in n and hi not in n for n in c._private_networks_exceptions)
        )

    @property
    def is_global(self):
        return not self.is_private


class _BaseConstants:
    _private_networks = []


_BaseNetwork._constants = _BaseConstants


class _BaseV4:
    __slots__ = ()
    _version = 4
    _ALL_ONES = (2**IPV4LENGTH) - 1
    _max_prefixlen = IPV4LENGTH
    _netmask_cache = {}
    _allow_ip_mask = True

    def _explode_shorthand_ip_string(self):
        return str(self)

    @classmethod
    def _ip_int_from_string(cls, ip_str):
        if not ip_str:
            raise AddressValueError('Address cannot be empty')

        octets = ip_str.split('.')
        if len(octets) != 4:
            raise AddressValueError("Expected 4 octets in %r" % ip_str)

        try:
            return int.from_bytes(map(cls._parse_octet, octets), 'big')
        except ValueError as exc:
            raise AddressValueError("%s in %r" % (exc, ip_str)) from None

    @classmethod
    def _parse_octet(cls, s):
        if not (1 <= len(s) <= 3 and s.isascii() and s.isdigit()) or (len(s) > 1 and s[0] == '0'):
            raise ValueError(f'Invalid decimal octet {s!r}')
        val = int(s, 10)
        if val > 255:
            raise ValueError(f'Octet {val} (> 255) not permitted')
        return val

    @classmethod
    def _string_from_ip_int(cls, ip_int):
        return '.'.join(map(str, ip_int.to_bytes(4, 'big')))

    def _reverse_pointer(self):
        return '.'.join(str(self).split('.')[::-1]) + '.in-addr.arpa'

class IPv4Address(_BaseV4, _BaseAddress):
    __slots__ = ('_ip', '__weakref__')

    def __init__(self, address):
        ip_int = self._init_ip(address)
        if ip_int is not None:
            self._ip = ip_int
            return
        addr_str = str(address)
        if '/' in addr_str:
            raise AddressValueError(f"Unexpected '/' in {address!r}")
        self._ip = self._ip_int_from_string(addr_str)



    @property
    def ipv6_mapped(self):
        return IPv6Address(f'::ffff:{self}')


class IPv4Network(_BaseV4, _BaseNetwork):
    _address_class = IPv4Address

    @property
    def is_global(self):
        return not self._within(self._constants._public_network) and not self.is_private


class _IPv4Constants:
    _linklocal_network = IPv4Network('169.254.0.0/16')
    _loopback_network = IPv4Network('127.0.0.0/8')
    _multicast_network = IPv4Network('224.0.0.0/4')
    _public_network = IPv4Network('100.64.0.0/10')
    _private_networks = _nets(
        IPv4Network,
        '0.0.0.0/8', '10.0.0.0/8', '127.0.0.0/8', '169.254.0.0/16',
        '172.16.0.0/12', '192.0.0.0/24', '192.0.0.170/31', '192.0.2.0/24',
        '192.168.0.0/16', '198.18.0.0/15', '198.51.100.0/24',
        '203.0.113.0/24', '240.0.0.0/4', '255.255.255.255/32',
    )
    _private_networks_exceptions = _nets(IPv4Network, '192.0.0.9/32', '192.0.0.10/32')
    _reserved_networks = _nets(IPv4Network, '240.0.0.0/4')


IPv4Address._constants = _IPv4Constants
IPv4Network._constants = _IPv4Constants


class _BaseV6:
    __slots__ = ()
    _version = 6
    _ALL_ONES = (2**IPV6LENGTH) - 1
    _HEXTET_COUNT = 8
    _HEX_DIGITS = frozenset('0123456789ABCDEFabcdef')
    _max_prefixlen = IPV6LENGTH
    _netmask_cache = {}
    _allow_ip_mask = False

    @classmethod
    def _ip_int_from_string(cls, ip_str):
        if not ip_str or len(ip_str) > 45:
            raise AddressValueError(f'Invalid IPv6 address length in {ip_str[:45]!r}')
        parts = ip_str.split(':', maxsplit=9)
        if len(parts) < 3:
            raise AddressValueError(f'At least 3 parts expected in {ip_str!r}')
        if '.' in parts[-1]:
            try:
                v4 = IPv4Address(parts.pop())._ip
            except AddressValueError as exc:
                raise AddressValueError(f'{exc} in {ip_str!r}') from None
            parts.extend((f'{v4 >> 16:x}', f'{v4 & 0xFFFF:x}'))
        if len(parts) > 9:
            raise AddressValueError(f'At most 8 colons permitted in {ip_str!r}')

        skip = None
        for i in range(1, len(parts) - 1):
            if not parts[i]:
                if skip is not None:
                    raise AddressValueError(f"At most one '::' permitted in {ip_str!r}")
                skip = i

        if skip is not None:
            hi, lo = skip, len(parts) - skip - 1
            if not parts[0]:
                hi -= 1
                if hi:
                    raise AddressValueError(f"Leading ':' only permitted in '::' in {ip_str!r}")
            if not parts[-1]:
                lo -= 1
                if lo:
                    raise AddressValueError(f"Trailing ':' only permitted in '::' in {ip_str!r}")
            skipped = 8 - (hi + lo)
            if skipped < 1:
                raise AddressValueError(f"Expected at most 7 other parts with '::' in {ip_str!r}")
        else:
            if len(parts) != 8 or not parts[0] or not parts[-1]:
                raise AddressValueError(f"Invalid IPv6 structure without '::' in {ip_str!r}")
            hi, lo, skipped = 8, 0, 0

        try:
            ip_int = 0
            for idx in range(hi):
                ip_int = (ip_int << 16) | cls._parse_hextet(parts[idx])
            ip_int <<= 16 * skipped
            for idx in range(-lo, 0):
                ip_int = (ip_int << 16) | cls._parse_hextet(parts[idx])
            return ip_int
        except ValueError as exc:
            raise AddressValueError(f'{exc} in {ip_str!r}') from None

    @classmethod
    def _parse_hextet(cls, hextet_str):
        if len(hextet_str) > 4 or not cls._HEX_DIGITS.issuperset(hextet_str):
            raise ValueError(f'Invalid hex hextet {hextet_str!r}')
        return int(hextet_str, 16)

    @classmethod
    def _compress_hextets(cls, hextets):
        best_start = cur_start = -1
        best_len = cur_len = 0
        for idx, h in enumerate(hextets):
            if h == '0':
                if cur_start == -1:
                    cur_start = idx
                cur_len += 1
                if cur_len > best_len:
                    best_len, best_start = cur_len, cur_start
            else:
                cur_start, cur_len = -1, 0
        if best_len > 1:
            end = best_start + best_len
            if end == len(hextets):
                hextets.append('')
            hextets[best_start:end] = ['']
            if best_start == 0:
                hextets.insert(0, '')
        return hextets

    @classmethod
    def _string_from_ip_int(cls, ip_int):
        if ip_int > cls._ALL_ONES:
            raise ValueError('IPv6 address is too large')
        hextets = [f'{(ip_int >> s) & 0xFFFF:x}' for s in range(112, -1, -16)]
        return ':'.join(cls._compress_hextets(hextets))

    def _explode_ip_int(self, ip_int):
        hex_str = f'{ip_int:032x}'
        return ':'.join(hex_str[x:x + 4] for x in range(0, 32, 4))

    def _target_ip(self):
        addr = self.network_address if isinstance(self, _BaseNetwork) else self
        if addr._scope_id:
            raise AddressValueError(f'Scoped IPv6 address not permitted in {self!r}')
        return addr._ip

    def _explode_shorthand_ip_string(self):
        raw = self._explode_ip_int(self._target_ip())
        return f'{raw}/{self._prefixlen}' if isinstance(self, _BaseNetwork) else raw

    def _reverse_pointer(self):
        s = f'{self._target_ip():032x}'
        if isinstance(self, _BaseNetwork):
            s = f'{s}/{self._prefixlen}'
        return '.'.join(s[::-1]) + '.ip6.arpa'

    @staticmethod
    def _split_scope_id(ip_str):
        addr, sep, scope_id = ip_str.partition('%')
        if not sep:
            scope_id = None
        elif not scope_id or '%' in scope_id:
            raise AddressValueError('Invalid IPv6 address: "%r"' % ip_str)
        return addr, scope_id

class IPv6Address(_BaseV6, _BaseAddress):
    __slots__ = ('_ip', '_scope_id', '__weakref__')

    def __init__(self, address):
        ip_int = self._init_ip(address)
        if ip_int is not None:
            self._ip = ip_int
            self._scope_id = None
            return
        addr_str = str(address)
        if '/' in addr_str:
            raise AddressValueError(f"Unexpected '/' in {address!r}")
        addr_str, self._scope_id = self._split_scope_id(addr_str)
        self._ip = self._ip_int_from_string(addr_str)

    def _explode_shorthand_ip_string(self):
        raw = self._explode_ip_int(self._target_ip())
        v4 = self.ipv4_mapped
        return f'{raw[:30]}{v4}' if v4 is not None else raw

    def __str__(self):
        v4 = self.ipv4_mapped
        ip_str = f'{self._string_from_ip_int(self._ip >> 32)}:{v4}' if v4 is not None else super().__str__()
        return f'{ip_str}%{self._scope_id}' if self._scope_id else ip_str

    def __hash__(self):
        return hash((self._ip, self._scope_id))

    def __eq__(self, other):
        address_equal = super().__eq__(other)
        if address_equal is NotImplemented:
            return NotImplemented
        if not address_equal:
            return False
        return self._scope_id == getattr(other, '_scope_id', None)

    def __reduce__(self):
        return (self.__class__, (str(self),))

    @property
    def scope_id(self):
        return self._scope_id



    @property
    def is_site_local(self):
        return self in self._constants._sitelocal_network

    @property
    def ipv4_mapped(self):
        if (self._ip >> 32) != 0xFFFF:
            return None
        return IPv4Address(self._ip & 0xFFFFFFFF)

    @property
    def teredo(self):
        if (self._ip >> 96) != 0x20010000:
            return None
        return (IPv4Address((self._ip >> 64) & 0xFFFFFFFF),
                IPv4Address(~self._ip & 0xFFFFFFFF))

    @property
    def sixtofour(self):
        if (self._ip >> 112) != 0x2002:
            return None
        return IPv4Address((self._ip >> 80) & 0xFFFFFFFF)


class IPv6Network(_BaseV6, _BaseNetwork):
    _address_class = IPv6Address

    def hosts(self):
        lo, hi = self._bounds()
        return self._iter_range(lo + 1, hi + 1)

    is_site_local = _net_flag(IPv6Address.is_site_local)


class _IPv6Constants:
    _linklocal_network = IPv6Network('fe80::/10')
    _loopback_network = IPv6Network('::1/128')
    _multicast_network = IPv6Network('ff00::/8')
    _public_network = None
    _private_networks = _nets(
        IPv6Network,
        '::1/128', '::/128', '::ffff:0:0/96', '64:ff9b:1::/48',
        '100::/64', '2001::/23', '2001:db8::/32', '2002::/16',
        '3fff::/20', 'fc00::/7', 'fe80::/10',
    )
    _private_networks_exceptions = _nets(
        IPv6Network,
        '2001:1::1/128', '2001:1::2/128', '2001:3::/32',
        '2001:4:112::/48', '2001:20::/28', '2001:30::/28',
    )
    _reserved_networks = _nets(
        IPv6Network,
        '::/8', '100::/8', '200::/7', '400::/6', '800::/5',
        '1000::/4', '4000::/3', '6000::/3', '8000::/3', 'A000::/3',
        'C000::/3', 'E000::/4', 'F000::/5', 'F800::/6', 'FE00::/9',
    )
    _sitelocal_network = IPv6Network('fec0::/10')


IPv6Address._constants = _IPv6Constants
IPv6Network._constants = _IPv6Constants
