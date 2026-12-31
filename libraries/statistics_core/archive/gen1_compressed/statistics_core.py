"""Compressed, factored Core API implementation (L*) after CEGIS breaker refinement.

Discovers shared primitives across the 14 Core statistics functions:
- _exact_ratio / _coerce / _convert: exact rational representation & type coercion
- _accum: unified 1-pass exact sum & sum-of-squares accumulator (replaces _sum + _ss)
- _sqrt_frac: unified correctly-rounded float/Decimal fraction square root
- _spread: unified variance/pvariance/stdev/pstdev kernel
- _sorted: shared validated order-statistic preparation
- _fail_neg: shared non-negativity guard iterator
"""

import math
import numbers
import sys
from bisect import bisect_left, bisect_right
from collections import Counter
from decimal import Decimal
from fractions import Fraction
from functools import reduce
from itertools import groupby, repeat
from math import exp, fsum, inf, isqrt, log, nan, sumprod

_SQRT_BITS = 2 * sys.float_info.mant_dig + 3


class StatisticsError(ValueError):
    pass


def _exact_ratio(x):
    try:
        return x.as_integer_ratio()
    except AttributeError:
        pass
    except (OverflowError, ValueError):
        return x, None
    try:
        return x.numerator, x.denominator
    except AttributeError:
        raise TypeError(f"unsupported type {type(x).__name__}")


def _coerce(T, S):
    if T is S or S is int or S is bool:
        return T
    if T is int:
        return S
    if issubclass(S, T) or issubclass(T, int):
        return S
    if issubclass(T, S) or issubclass(S, int):
        return T
    if issubclass(T, Fraction) and issubclass(S, float):
        return S
    if issubclass(T, float) and issubclass(S, Fraction):
        return T
    raise TypeError(f"cannot coerce {T.__name__} and {S.__name__}")


def _convert(val, T):
    if type(val) is T:
        return val
    if issubclass(T, int) and val.denominator != 1:
        T = float
    try:
        return T(val)
    except TypeError:
        if issubclass(T, Decimal):
            return T(val.numerator) / T(val.denominator)
        raise


def _accum(data, sq=False):
    n = 0
    types = set()
    add_t = types.add
    sx_p = {}
    sx_get = sx_p.get
    sxx_p = {}
    sxx_get = sxx_p.get
    for typ, vals in groupby(data, type):
        add_t(typ)
        if sq:
            for num, den in map(_exact_ratio, vals):
                n += 1
                sx_p[den] = sx_get(den, 0) + num
                sxx_p[den] = sxx_get(den, 0) + num * num
        else:
            for num, den in map(_exact_ratio, vals):
                n += 1
                sx_p[den] = sx_get(den, 0) + num
    T = reduce(_coerce, types, int)
    if not n:
        return T, Fraction(0), 0
    if None in sx_p:
        return T, sx_p[None], n
    sx = sum(Fraction(num, den) for den, num in sx_p.items())
    if not sq:
        return T, sx, n
    sxx = sum(Fraction(num, den * den) for den, num in sxx_p.items())
    return T, (n * sxx - sx * sx) / n, n


def _sqrt_frac(n, m, is_dec):
    if is_dec:
        if n <= 0:
            if not n:
                return Decimal("0.0")
            n, m = -n, -m
        root = (Decimal(n) / Decimal(m)).sqrt()
        nr, dr = root.as_integer_ratio()
        for cand, sign in ((root.next_plus(), 1), (root.next_minus(), -1)):
            nc, dc = cand.as_integer_ratio()
            if sign * (4 * n * (dr * dc) ** 2 - m * (dr * nc + dc * nr) ** 2) > 0:
                return cand
        return root
    q = (n.bit_length() - m.bit_length() - _SQRT_BITS) // 2
    num, den = (n, m << 2 * q) if q >= 0 else (n << -2 * q, m)
    a = isqrt(num // den)
    rto = a | (a * a * den != num)
    return (rto << q) / 1 if q >= 0 else rto / (1 << -q)


def _spread(data, c, ddof, root=False):
    if c is not None:
        T, ss, n = _accum(((d := x - c) * d for x in data))
    else:
        T, ss, n = _accum(data, sq=True)
    if n <= ddof:
        raise StatisticsError("insufficient data")
    mss = ss / (n - ddof)
    if not root:
        return _convert(mss, T)
    try:
        num, den = mss.numerator, mss.denominator
    except AttributeError:
        raise ValueError("non-finite data")
    return _sqrt_frac(num, den, issubclass(T, Decimal))


def _sorted(data):
    s = sorted(data)
    if not s:
        raise StatisticsError("empty data")
    return s, len(s)


def _fail_neg(values):
    for x in values:
        if x < 0:
            raise StatisticsError("negative value")
        yield x


def mean(data):
    T, total, n = _accum(data)
    if n < 1:
        raise StatisticsError("empty data")
    return _convert(total / n, T)


def fmean(data, weights=None):
    if weights is None:
        try:
            n = len(data)
        except TypeError:
            n = 0
            def _cnt(it):
                nonlocal n
                for n, x in enumerate(it, 1):
                    yield x
            data = _cnt(data)
        total = fsum(data)
        if not n:
            raise StatisticsError("empty data")
        return total / n
    ws = weights if isinstance(weights, (list, tuple)) else list(weights)
    try:
        num = sumprod(data, ws)
    except ValueError:
        raise StatisticsError("length mismatch")
    den = fsum(ws)
    if not den:
        raise StatisticsError("zero weights")
    return num / den


def geometric_mean(data):
    n = 0
    zero = False
    def _pos(it):
        nonlocal n, zero
        for n, x in enumerate(it, 1):
            if x > 0.0 or math.isnan(x):
                yield x
            elif x == 0.0:
                zero = True
            else:
                raise StatisticsError("negative value")
    total = fsum(map(log, _pos(data)))
    if not n:
        raise StatisticsError("empty data")
    if math.isnan(total):
        return nan
    if zero:
        return nan if total == inf else 0.0
    return exp(total / n)


def harmonic_mean(data, weights=None):
    if iter(data) is data:
        data = list(data)
    n = len(data)
    if n < 1:
        raise StatisticsError("empty data")
    if n == 1 and weights is None:
        x = data[0]
        if not isinstance(x, (numbers.Real, Decimal)):
            raise TypeError("unsupported type")
        if x < 0:
            raise StatisticsError("negative value")
        return x
    if weights is None:
        ws = repeat(1, n)
        sw = n
    else:
        ws = list(weights) if iter(weights) is weights else weights
        if len(ws) != n:
            raise StatisticsError("length mismatch")
        _, sw, _ = _accum(_fail_neg(ws))
    try:
        T, total, _ = _accum(w / x if w else 0 for w, x in zip(ws, _fail_neg(data)))
    except ZeroDivisionError:
        return 0
    if total <= 0:
        raise StatisticsError("non-positive total")
    return _convert(sw / total, T)


def median(data):
    s, n = _sorted(data)
    m = n // 2
    return s[m] if n & 1 else (s[m - 1] + s[m]) / 2


def median_low(data):
    s, n = _sorted(data)
    return s[(n - 1) // 2]


def median_high(data):
    s, n = _sorted(data)
    return s[n // 2]


def median_grouped(data, interval=1.0):
    s, n = _sorted(data)
    x = s[n // 2]
    i = bisect_left(s, x)
    j = bisect_right(s, x, lo=i)
    try:
        iv, xf = float(interval), float(x)
    except ValueError:
        raise TypeError("cannot convert to float")
    return (xf - iv / 2.0) + iv * (n / 2 - i) / (j - i)


def mode(data):
    pairs = Counter(iter(data)).most_common(1)
    if not pairs:
        raise StatisticsError("empty data")
    return pairs[0][0]


def multimode(data):
    counts = Counter(iter(data))
    if not counts:
        return []
    top = max(counts.values())
    return [k for k, v in counts.items() if v == top]


def pvariance(data, mu=None):
    return _spread(data, mu, 0)


def variance(data, xbar=None):
    return _spread(data, xbar, 1)


def pstdev(data, mu=None):
    return _spread(data, mu, 0, True)


def stdev(data, xbar=None):
    return _spread(data, xbar, 1, True)
