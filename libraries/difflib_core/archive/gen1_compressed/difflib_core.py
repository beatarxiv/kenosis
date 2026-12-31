"""Compressed difflib Core API (L*) — zero difflib imports, 100% CPython 3.13 parity."""

__all__ = [
    'get_close_matches', 'ndiff', 'restore', 'SequenceMatcher',
    'Differ', 'IS_CHARACTER_JUNK', 'IS_LINE_JUNK', 'Match',
]

from collections import namedtuple as _namedtuple
from heapq import nlargest as _nlargest
from re import compile as _re_compile
from types import GenericAlias

Match = _namedtuple('Match', 'a b size')

_TAG_CHARS = {
    'replace': ('^', '^'),
    'delete': ('-', ''),
    'insert': ('', '+'),
    'equal': (' ', ' '),
}


def _dump(prefix, seq, lo, hi):
    for i in range(lo, hi):
        yield prefix + seq[i]


class SequenceMatcher:
    def __init__(self, isjunk=None, a='', b='', autojunk=True):
        self.isjunk = isjunk
        self.a = self.b = None
        self.autojunk = autojunk
        self.set_seqs(a, b)

    def set_seqs(self, a, b):
        self.set_seq1(a)
        self.set_seq2(b)

    def set_seq1(self, a):
        if a is self.a:
            return
        self.a = a
        self.matching_blocks = self.opcodes = None

    def set_seq2(self, b):
        if b is self.b:
            return
        self.b = b
        self.matching_blocks = self.opcodes = self.fullbcount = None
        self.__chain_b()

    def __chain_b(self):
        b = self.b
        self.b2j = b2j = {}
        for i, elt in enumerate(b):
            b2j.setdefault(elt, []).append(i)

        isjunk = self.isjunk
        self.bjunk = {elt for elt in b2j if isjunk(elt)} if isjunk else set()
        for elt in self.bjunk:
            del b2j[elt]

        n = len(b)
        ntest = n // 100 + 1
        self.bpopular = {elt for elt, idxs in b2j.items() if len(idxs) > ntest} if self.autojunk and n >= 200 else set()
        for elt in self.bpopular:
            del b2j[elt]

    def find_longest_match(self, alo=0, ahi=None, blo=0, bhi=None):
        a, b, b2j, isbjunk = self.a, self.b, self.b2j, self.bjunk.__contains__
        ahi = len(a) if ahi is None else ahi
        bhi = len(b) if bhi is None else bhi
        besti, bestj, bestsize = alo, blo, 0
        j2len = {}
        for i in range(alo, ahi):
            j2lenget = j2len.get
            newj2len = {}
            for j in b2j.get(a[i], ()):
                if j < blo:
                    continue
                if j >= bhi:
                    break
                k = newj2len[j] = j2lenget(j - 1, 0) + 1
                if k > bestsize:
                    besti, bestj, bestsize = i - k + 1, j - k + 1, k
            j2len = newj2len

        for want_junk in (False, True):
            while besti > alo and bestj > blo and isbjunk(b[bestj - 1]) is want_junk and a[besti - 1] == b[bestj - 1]:
                besti, bestj, bestsize = besti - 1, bestj - 1, bestsize + 1
            while besti + bestsize < ahi and bestj + bestsize < bhi and isbjunk(b[bestj + bestsize]) is want_junk and a[besti + bestsize] == b[bestj + bestsize]:
                bestsize += 1

        return Match(besti, bestj, bestsize)

    def get_matching_blocks(self):
        if self.matching_blocks is not None:
            return self.matching_blocks
        la, lb = len(self.a), len(self.b)
        queue = [(0, la, 0, lb)]
        matching_blocks = []
        while queue:
            alo, ahi, blo, bhi = queue.pop()
            i, j, k = x = self.find_longest_match(alo, ahi, blo, bhi)
            if k:
                matching_blocks.append(x)
                if alo < i and blo < j:
                    queue.append((alo, i, blo, j))
                if i + k < ahi and j + k < bhi:
                    queue.append((i + k, ahi, j + k, bhi))
        matching_blocks.sort()

        i1 = j1 = k1 = 0
        non_adjacent = []
        for i2, j2, k2 in (*matching_blocks, (la, lb, 0)):
            if k2 and i1 + k1 == i2 and j1 + k1 == j2:
                k1 += k2
            else:
                if k1:
                    non_adjacent.append(Match(i1, j1, k1))
                i1, j1, k1 = i2, j2, k2
        non_adjacent.append(Match(la, lb, 0))
        self.matching_blocks = non_adjacent
        return non_adjacent

    def get_opcodes(self):
        if self.opcodes is not None:
            return self.opcodes
        i = j = 0
        self.opcodes = answer = []
        for ai, bj, size in self.get_matching_blocks():
            tag = 'replace' if i < ai and j < bj else 'delete' if i < ai else 'insert' if j < bj else ''
            if tag:
                answer.append((tag, i, ai, j, bj))
            i, j = ai + size, bj + size
            if size:
                answer.append(('equal', ai, i, bj, j))
        return answer

    def get_grouped_opcodes(self, n=3):
        codes = self.get_opcodes() or [("equal", 0, 1, 0, 1)]
        if codes[0][0] == 'equal':
            tag, i1, i2, j1, j2 = codes[0]
            codes[0] = (tag, max(i1, i2 - n), i2, max(j1, j2 - n), j2)
        if codes[-1][0] == 'equal':
            tag, i1, i2, j1, j2 = codes[-1]
            codes[-1] = (tag, i1, min(i2, i1 + n), j1, min(j2, j1 + n))

        nn = n + n
        group = []
        for tag, i1, i2, j1, j2 in codes:
            if tag == 'equal' and i2 - i1 > nn:
                group.append((tag, i1, min(i2, i1 + n), j1, min(j2, j1 + n)))
                yield group
                group = []
                i1, j1 = max(i1, i2 - n), max(j1, j2 - n)
            group.append((tag, i1, i2, j1, j2))
        if group and not (len(group) == 1 and group[0][0] == 'equal'):
            yield group

    def _ratio(self, matches):
        total = len(self.a) + len(self.b)
        return 2.0 * matches / total if total else 1.0

    def ratio(self):
        return self._ratio(sum(triple[-1] for triple in self.get_matching_blocks()))

    def quick_ratio(self):
        if self.fullbcount is None:
            fbc = self.fullbcount = {}
            for elt in self.b:
                fbc[elt] = fbc.get(elt, 0) + 1
        fbc = self.fullbcount
        avail = {}
        matches = 0
        for elt in self.a:
            numb = avail[elt] if elt in avail else fbc.get(elt, 0)
            avail[elt] = numb - 1
            if numb > 0:
                matches += 1
        return self._ratio(matches)

    def real_quick_ratio(self):
        return self._ratio(min(len(self.a), len(self.b)))

    __class_getitem__ = classmethod(GenericAlias)


def get_close_matches(word, possibilities, n=3, cutoff=0.6):
    if not n > 0:
        raise ValueError("n must be > 0: %r" % (n,))
    if not 0.0 <= cutoff <= 1.0:
        raise ValueError("cutoff must be in [0.0, 1.0]: %r" % (cutoff,))
    result = []
    s = SequenceMatcher()
    s.set_seq2(word)
    for x in possibilities:
        s.set_seq1(x)
        if s.real_quick_ratio() >= cutoff and s.quick_ratio() >= cutoff and (r := s.ratio()) >= cutoff:
            result.append((r, x))
    return [x for _, x in _nlargest(n, result)]


class Differ:
    def __init__(self, linejunk=None, charjunk=None):
        self.linejunk = linejunk
        self.charjunk = charjunk

    def compare(self, a, b):
        for tag, alo, ahi, blo, bhi in SequenceMatcher(self.linejunk, a, b).get_opcodes():
            if tag == 'replace':
                yield from self._fancy_replace(a, alo, ahi, b, blo, bhi)
            elif tag == 'insert':
                yield from _dump('+ ', b, blo, bhi)
            elif tag in ('delete', 'equal'):
                yield from _dump('- ' if tag == 'delete' else '  ', a, alo, ahi)
            else:
                raise ValueError('unknown tag %r' % (tag,))

    def _fancy_replace(self, a, alo, ahi, b, blo, bhi):
        best_ratio, cutoff = 0.74, 0.75
        cruncher = SequenceMatcher(self.charjunk)
        eqi = eqj = None

        for j in range(blo, bhi):
            bj = b[j]
            cruncher.set_seq2(bj)
            for i in range(alo, ahi):
                ai = a[i]
                if ai == bj:
                    if eqi is None:
                        eqi, eqj = i, j
                    continue
                cruncher.set_seq1(ai)
                if cruncher.real_quick_ratio() > best_ratio and cruncher.quick_ratio() > best_ratio and (r := cruncher.ratio()) > best_ratio:
                    best_ratio, best_i, best_j = r, i, j

        if best_ratio < cutoff:
            if eqi is None:
                first, second = _dump('- ', a, alo, ahi), _dump('+ ', b, blo, bhi)
                if bhi - blo < ahi - alo:
                    first, second = second, first
                yield from first
                yield from second
                return
            best_i, best_j = eqi, eqj
        else:
            eqi = None

        yield from self._fancy_helper(a, alo, best_i, b, blo, best_j)

        aelt, belt = a[best_i], b[best_j]
        if eqi is None:
            atags = btags = ""
            cruncher.set_seqs(aelt, belt)
            for tag, ai1, ai2, bj1, bj2 in cruncher.get_opcodes():
                if tag not in _TAG_CHARS:
                    raise ValueError('unknown tag %r' % (tag,))
                ca, cb = _TAG_CHARS[tag]
                atags += ca * (ai2 - ai1)
                btags += cb * (bj2 - bj1)
            yield from self._qformat(aelt, belt, atags, btags)
        else:
            yield '  ' + aelt

        yield from self._fancy_helper(a, best_i + 1, ahi, b, best_j + 1, bhi)

    def _fancy_helper(self, a, alo, ahi, b, blo, bhi):
        if alo < ahi:
            yield from self._fancy_replace(a, alo, ahi, b, blo, bhi) if blo < bhi else _dump('- ', a, alo, ahi)
        elif blo < bhi:
            yield from _dump('+ ', b, blo, bhi)

    def _qformat(self, aline, bline, atags, btags):
        for pfx, line, tags in (('- ', aline, atags), ('+ ', bline, btags)):
            yield pfx + line
            t = ''.join(c if tc == ' ' and c.isspace() else tc for c, tc in zip(line, tags)).rstrip()
            if t:
                yield f'? {t}\n'


def IS_LINE_JUNK(line, pat=_re_compile(r"\s*(?:#\s*)?$").match):
    return pat(line) is not None


def IS_CHARACTER_JUNK(ch, ws=" \t"):
    return ch in ws


def ndiff(a, b, linejunk=None, charjunk=IS_CHARACTER_JUNK):
    return Differ(linejunk, charjunk).compare(a, b)


def restore(delta, which):
    w = int(which)
    if w not in (1, 2):
        raise ValueError('unknown delta choice (must be 1 or 2): %r' % which)
    prefixes = ("  ", "- " if w == 1 else "+ ")
    for line in delta:
        if line[:2] in prefixes:
            yield line[2:]
