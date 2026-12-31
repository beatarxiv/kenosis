"""Public unit test suite for difflib_core (zero stdlib difflib imports)."""

from __future__ import annotations

import itertools
import types

import pytest


# ---------------------------------------------------------------------------
# Match namedtuple and SequenceMatcher core operations
# ---------------------------------------------------------------------------


def test_match_namedtuple_and_generic_alias(mod):
    m = mod.Match(1, 2, 3)
    assert mod.Match._fields == ("a", "b", "size")
    assert (m.a, m.b, m.size) == (1, 2, 3)
    assert m == (1, 2, 3)
    assert isinstance(m, tuple)
    alias = mod.SequenceMatcher[str]
    assert alias.__origin__ is mod.SequenceMatcher
    assert alias.__args__ == (str,)


def test_sequence_matcher_basic_matching_and_opcodes(mod):
    s = mod.SequenceMatcher(None, "qabxcd", "abycdf")
    assert s.find_longest_match(0, 6, 0, 6) == mod.Match(1, 0, 2)
    assert s.get_matching_blocks() == [
        mod.Match(1, 0, 2),
        mod.Match(4, 3, 2),
        mod.Match(6, 6, 0),
    ]
    assert s.get_opcodes() == [
        ("delete", 0, 1, 0, 0),
        ("equal", 1, 3, 0, 2),
        ("replace", 3, 4, 2, 3),
        ("equal", 4, 6, 3, 5),
        ("insert", 6, 6, 5, 6),
    ]


def test_sequence_matcher_ratios_and_bounds(mod):
    s = mod.SequenceMatcher(None, "abcd", "bcde")
    assert s.ratio() == 0.75
    assert s.quick_ratio() == 0.75
    assert s.real_quick_ratio() == 1.0
    assert 0.0 <= s.ratio() <= s.quick_ratio() <= s.real_quick_ratio() <= 1.0

    empty = mod.SequenceMatcher(None, "", "")
    assert empty.ratio() == 1.0
    assert empty.quick_ratio() == 1.0
    assert empty.real_quick_ratio() == 1.0


def test_sequence_matcher_isjunk_behavior(mod):
    s = mod.SequenceMatcher(lambda x: x == " ", " abcd", "abcd abcd")
    assert s.find_longest_match(0, 5, 0, 9) == mod.Match(1, 0, 4)
    # Without junk, the leading space extends the second match to length 5
    s_no_junk = mod.SequenceMatcher(None, " abcd", "abcd abcd")
    assert s_no_junk.find_longest_match(0, 5, 0, 9) == mod.Match(0, 4, 5)
    # Adjacent non-junk blocks separated by matching junk collapse into one block
    s_adj = mod.SequenceMatcher(lambda x: x == " ", "a b c", "a b c")
    assert s_adj.get_matching_blocks() == [mod.Match(0, 0, 5), mod.Match(5, 5, 0)]


def test_sequence_matcher_isjunk_called_once_per_unique_element(mod):
    seen = []

    def jfn(x):
        seen.append(x)
        return x == " "

    s = mod.SequenceMatcher(jfn, "a b", "a b a b ")
    assert seen == ["a", " ", "b"]
    assert s.bjunk == {" "}
    assert " " not in s.b2j


def test_sequence_matcher_autojunk_threshold(mod):
    # Length 199: below threshold (200), popular element stays in b2j
    b199 = ["HOT"] * 10 + [f"u{i}" for i in range(189)]
    s199 = mod.SequenceMatcher(None, b199, b199, autojunk=True)
    assert s199.bpopular == set()
    assert "HOT" in s199.b2j

    # Length 200: ntest = 200 // 100 + 1 = 3; 4 occurrences is > 3 -> popular
    b200 = ["HOT"] * 4 + [f"u{i}" for i in range(196)]
    s200_on = mod.SequenceMatcher(None, b200, b200, autojunk=True)
    assert "HOT" in s200_on.bpopular
    assert "HOT" not in s200_on.b2j

    s200_off = mod.SequenceMatcher(None, b200, b200, autojunk=False)
    assert s200_off.bpopular == set()
    assert "HOT" in s200_off.b2j


def test_sequence_matcher_stateful_set_seq_invalidation(mod):
    s = mod.SequenceMatcher(None, "abcd", "bcde")
    assert s.ratio() == 0.75
    assert s.quick_ratio() == 0.75
    assert s.get_opcodes() is not None
    assert s.matching_blocks is not None
    assert s.opcodes is not None
    assert s.fullbcount is not None

    # set_seq1 invalidates matching_blocks and opcodes, preserves b2j and fullbcount
    old_b2j = s.b2j
    old_fbc = s.fullbcount
    s.set_seq1("bcde")
    assert s.matching_blocks is None
    assert s.opcodes is None
    assert s.b2j is old_b2j
    assert s.fullbcount is old_fbc
    assert s.ratio() == 1.0

    # set_seq2 invalidates matching_blocks, opcodes, and fullbcount
    s.set_seq2("zzzz")
    assert s.matching_blocks is None
    assert s.opcodes is None
    assert s.fullbcount is None
    assert s.ratio() == 0.0


def test_sequence_matcher_identity_short_circuit(mod):
    la = [1, 2, 3]
    lb = [1, 2, 3]
    s = mod.SequenceMatcher(None, la, lb)
    assert s.ratio() == 1.0
    la.append(4)
    # Same object reference: set_seq1 short-circuits on `is`
    s.set_seq1(la)
    assert s.matching_blocks is not None
    # Fresh list with equal contents: invalidates caches
    s.set_seq1(list(la))
    assert s.matching_blocks is None
    assert s.ratio() < 1.0


def test_sequence_matcher_b2j_is_plain_dict(mod):
    s = mod.SequenceMatcher(None, "abc", "def")
    assert type(s.b2j) is dict
    with pytest.raises(KeyError):
        _ = s.b2j["missing"]
    assert not hasattr(s, "isbjunk")
    assert not hasattr(s, "isbpopular")


def test_sequence_matcher_non_string_and_unhashable(mod):
    s = mod.SequenceMatcher(None, [1, 2, 3, 4], [1, 3, 4, 5])
    assert s.get_matching_blocks() == [
        mod.Match(0, 0, 1),
        mod.Match(2, 1, 2),
        mod.Match(4, 4, 0),
    ]
    sb = mod.SequenceMatcher(None, b"hello world", b"hello there")
    assert sb.find_longest_match() == mod.Match(0, 0, 6)
    with pytest.raises(TypeError):
        mod.SequenceMatcher(None, [1], [[1]])


def test_sequence_matcher_get_grouped_opcodes(mod):
    a = list(map(str, range(1, 40)))
    b = a[:]
    b[8:8] = ["i"]
    b[20] += "x"
    b[23:28] = []
    b[30] += "y"
    s = mod.SequenceMatcher(None, a, b)
    gen = s.get_grouped_opcodes(3)
    assert isinstance(gen, types.GeneratorType)
    groups = list(gen)
    assert len(groups) == 3
    assert groups[0] == [
        ("equal", 5, 8, 5, 8),
        ("insert", 8, 8, 8, 9),
        ("equal", 8, 11, 9, 12),
    ]
    assert groups[1][0] == ("equal", 16, 19, 17, 20)
    assert groups[2][-1] == ("equal", 35, 38, 31, 34)


def test_sequence_matcher_get_grouped_opcodes_identical_is_empty(mod):
    s = mod.SequenceMatcher(None, ["a", "b"], ["a", "b"])
    assert list(s.get_grouped_opcodes(2)) == []


def test_sequence_matcher_deep_sequence_no_recursion_error(mod):
    a = [i if i % 2 == 0 else -i for i in range(1200)]
    b = [i if i % 2 == 0 else -i - 10000 for i in range(1200)]
    s = mod.SequenceMatcher(None, a, b, autojunk=False)
    blocks = s.get_matching_blocks()
    assert len(blocks) == 601
    assert s.ratio() == 0.5


# ---------------------------------------------------------------------------
# get_close_matches
# ---------------------------------------------------------------------------


def test_get_close_matches_basic_and_ties(mod):
    assert mod.get_close_matches("appel", ["ape", "apple", "peach", "puppy"]) == [
        "apple",
        "ape",
    ]
    assert mod.get_close_matches("apple", ["apple", "appl", "apples"], n=3, cutoff=1.0) == [
        "apple"
    ]
    assert mod.get_close_matches("xyz", ["a", "b", "c"], n=2, cutoff=0.0) == ["c", "b"]
    assert mod.get_close_matches("abc", []) == []


@pytest.mark.parametrize("n,cutoff", [(0, 0.6), (-1, 0.6), (3, -0.1), (3, 1.1)])
def test_get_close_matches_validation_errors(mod, n, cutoff):
    with pytest.raises(ValueError):
        mod.get_close_matches("abc", ["abc"], n=n, cutoff=cutoff)


# ---------------------------------------------------------------------------
# Differ, ndiff, restore, IS_LINE_JUNK, IS_CHARACTER_JUNK
# ---------------------------------------------------------------------------


def test_differ_and_ndiff_basic_and_restore_roundtrip(mod):
    a = [
        "  1. Beautiful is better than ugly.\n",
        "  2. Explicit is better than implicit.\n",
        "  3. Simple is better than complex.\n",
        "  4. Complex is better than complicated.\n",
    ]
    b = [
        "  1. Beautiful is better than ugly.\n",
        "  3.   Simple is better than complex.\n",
        "  4. Complicated is better than complex.\n",
        "  5. Flat is better than nested.\n",
    ]
    gen = mod.ndiff(a, b)
    assert isinstance(gen, types.GeneratorType)
    delta = list(gen)
    assert any(line.startswith("? ") for line in delta)
    assert list(mod.restore(delta, 1)) == a
    assert list(mod.restore(delta, 2)) == b


def test_differ_plain_replace_shorter_block_first(mod):
    delta = list(mod.Differ().compare(["aaaa\n", "bbbb\n", "cccc\n"], ["zzzz\n"]))
    assert delta == ["+ zzzz\n", "- aaaa\n", "- bbbb\n", "- cccc\n"]


def test_differ_fancy_replace_intraline_markers(mod):
    delta = list(mod.ndiff(["hello world\n"], ["hello  world\n"]))
    assert delta == ["- hello world\n", "+ hello  world\n", "?      +\n"]
    delta_del = list(mod.ndiff(["hello  world\n"], ["hello world\n"]))
    assert delta_del == ["- hello  world\n", "?      -\n", "+ hello world\n"]


def test_differ_fancy_replace_identical_junk_line_fallback(mod):
    d = mod.Differ(mod.IS_LINE_JUNK, mod.IS_CHARACTER_JUNK)
    a = ["xxx\n", "  # \n", "yyy\n"]
    b = ["zzz\n", "  # \n", "www\n"]
    delta = list(d.compare(a, b))
    assert "    # \n" in delta
    assert list(mod.restore(delta, 1)) == a
    assert list(mod.restore(delta, 2)) == b


def test_restore_laziness_and_validation(mod):
    pulls = 0

    def infinite_delta():
        nonlocal pulls
        for i in itertools.count():
            pulls += 1
            yield ("  " if i % 2 == 0 else "- ") + f"line{i}\n"

    out = list(itertools.islice(mod.restore(infinite_delta(), 1), 4))
    assert out == ["line0\n", "line1\n", "line2\n", "line3\n"]
    assert pulls == 4

    # Invalid `which` raises ValueError lazily on next(), not on call
    for bad in (0, 3, -1, "bad"):
        g = mod.restore(["  x\n"], bad)
        assert isinstance(g, types.GeneratorType)
        with pytest.raises(ValueError):
            next(g)


@pytest.mark.parametrize(
    "line,expected",
    [
        ("\n", True),
        ("   \n", True),
        ("  #  \n", True),
        ("#\n", True),
        ("##\n", False),
        ("# comment\n", False),
        ("code\n", False),
        ("", True),
    ],
)
def test_is_line_junk(mod, line, expected):
    assert mod.IS_LINE_JUNK(line) is expected


def test_is_character_junk(mod):
    assert mod.IS_CHARACTER_JUNK(" ") is True
    assert mod.IS_CHARACTER_JUNK("\t") is True
    assert mod.IS_CHARACTER_JUNK("\n") is False
    assert mod.IS_CHARACTER_JUNK("a") is False
    assert mod.IS_CHARACTER_JUNK("x", "xy") is True
    assert mod.IS_CHARACTER_JUNK(" ", "xy") is False
