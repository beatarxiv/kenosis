"""Public behavioral test suite for `mini_dsl_family` (42 tests across 6 mini-languages)."""

from __future__ import annotations

import pytest


# ---------------------------------------------------------------------------
# 1. kv_stencil (7 tests)
# ---------------------------------------------------------------------------


def test_kv_spec_error_hierarchy(family):
    assert issubclass(family.kv_stencil.SpecError, ValueError)


def test_kv_scalar_types_and_comments(family):
    doc = family.kv_stencil.parse_stencil(
        "# top comment\n"
        'title = "hello\\t\\"world\\"\\\\ok" # inline\n'
        "count:i = 12_345\n"
        "ratio:f = -2.5\n"
        "enabled:b = YES\n"
        "disabled:b = off\n"
        'items:l = [one,\t"two, three"\t, four]\n'
        "raw = a\rb\r\n"
    )
    assert doc == {
        "title": 'hello\t"world"\\ok',
        "count": 12345,
        "ratio": -2.5,
        "enabled": True,
        "disabled": False,
        "items": ["one", "two, three", "four"],
        "raw": "a\rb",
    }


def test_kv_sections_and_nested_blocks(family):
    doc = family.kv_stencil.parse_stencil(
        "[service.http]\n"
        "bind = 0.0.0.0\n"
        "limits:\n"
        "  max_conn:i = 256\n"
        "  tls:\n"
        "    strict:b = on\n"
        "  timeout:f = 1.5\n"
        "[service.metrics]\n"
        "tags:l = []\n"
    )
    assert doc == {
        "service": {
            "http": {
                "bind": "0.0.0.0",
                "limits": {"max_conn": 256, "tls": {"strict": True}, "timeout": 1.5},
            },
            "metrics": {"tags": []},
        }
    }


def test_kv_get_path_and_default(family):
    doc = {"net": {"port": 8080, "flag": None}}
    assert family.kv_stencil.get_path(doc, "net.port") == 8080
    assert family.kv_stencil.get_path(doc, "net.flag") is None
    assert family.kv_stencil.get_path(doc, "net.missing", 99) == 99
    with pytest.raises(family.kv_stencil.SpecError):
        family.kv_stencil.get_path(doc, "net.missing")


def test_kv_rejects_tabs_and_bad_dedent(family):
    with pytest.raises(family.kv_stencil.SpecError):
        family.kv_stencil.parse_stencil("\tkey = val\n")
    with pytest.raises(family.kv_stencil.SpecError):
        family.kv_stencil.parse_stencil("blk:\n    a = 1\n  b = 2\n")


def test_kv_rejects_duplicate_keys_and_section_collision(family):
    with pytest.raises(family.kv_stencil.SpecError):
        family.kv_stencil.parse_stencil("dup = 1\ndup = 2\n")
    with pytest.raises(family.kv_stencil.SpecError):
        family.kv_stencil.parse_stencil("node = leaf\n[node.sub]\nk = v\n")


def test_kv_rejects_malformed_typed_values(family):
    for bad in ("n:i = 1.5", "f:f = inf", "b:b = nope", "l:l = [a,]", 'q = "unterminated', "k: = v", "k :i = 1", "[ a ]"):
        with pytest.raises(family.kv_stencil.SpecError):
            family.kv_stencil.parse_stencil(bad)


# ---------------------------------------------------------------------------
# 2. tag_filter (7 tests)
# ---------------------------------------------------------------------------


def test_tag_spec_error_hierarchy(family):
    assert issubclass(family.tag_filter.SpecError, ValueError)


def test_tag_boolean_precedence_and_grouping(family):
    rec = {"env": "stage", "tier": 2, "owner": "core"}
    assert family.tag_filter.match_filter("env=prod OR tier>=2 AND owner=core", rec) is True
    assert family.tag_filter.match_filter("(env=prod OR tier<2) AND owner=core", rec) is False
    assert family.tag_filter.match_filter("NOT env=prod AND NOT tier>5", rec) is True


def test_tag_nested_dotted_fields_and_missing(family):
    rec = {"meta": {"region": "eu-west", "retries": 3}, "active": True}
    assert family.tag_filter.match_filter("meta.region=eu-west AND meta.retries=3", rec) is True
    assert family.tag_filter.match_filter("meta.missing!=anything", rec) is True
    assert family.tag_filter.match_filter("meta.missing=anything", rec) is False
    assert family.tag_filter.match_filter("meta.missing<10", rec) is False


def test_tag_glob_and_quoted_values(family):
    rec = {"host": "web-03.prod", "note": 'say "hi"'}
    assert family.tag_filter.match_filter("host~web-??.prod", rec) is True
    assert family.tag_filter.match_filter("host!~db-*", rec) is True
    assert family.tag_filter.match_filter("v~a*", {"v": "a*b"}) is True
    assert family.tag_filter.match_filter('note="say \\"hi\\""', rec) is True
    assert family.tag_filter.match_filter("dept=R&D AND state=OR", {"dept": "R&D", "state": "OR"}) is True


def test_tag_bool_and_numeric_equality_rules(family):
    rec = {"flag": True, "score": 5, "label": "5"}
    assert family.tag_filter.match_filter("flag=TRUE", rec) is True
    assert family.tag_filter.match_filter("flag>0", rec) is False
    assert family.tag_filter.match_filter("score=5.0", rec) is True
    assert family.tag_filter.match_filter('score="5.0"', rec) is False
    assert family.tag_filter.match_filter("label=5", rec) is True
    assert family.tag_filter.match_filter("score=1e3", {"score": 10**400}) is False


def test_tag_filter_records_preserves_order(family):
    rows = [{"id": 1, "k": "a"}, {"id": 2, "k": "b"}, {"id": 3, "k": "a"}]
    out = family.tag_filter.filter_records("k=a AND id>=1", rows)
    assert [r["id"] for r in out] == [1, 3]


def test_tag_rejects_syntax_and_non_numeric_range(family):
    for bad in ("", "(a=1", "a=1)", "a<abc", "AND=1", "a=1 a=2"):
        with pytest.raises(family.tag_filter.SpecError):
            family.tag_filter.compile_filter(bad)
    with pytest.raises(family.tag_filter.SpecError):
        family.tag_filter.filter_records("a=1", None)


# ---------------------------------------------------------------------------
# 3. cron_span (7 tests)
# ---------------------------------------------------------------------------


def test_cron_spec_error_hierarchy(family):
    assert issubclass(family.cron_span.SpecError, ValueError)


def test_cron_parse_schedule_structure(family):
    rules = family.cron_span.parse_schedule("mon-wed+fri@08:30..10:00/15m, sat@12:00..14:00/1h")
    assert rules == [
        {"days": (0, 1, 2, 4), "start": 510, "end": 600, "step": 15},
        {"days": (5,), "start": 720, "end": 840, "step": 60},
    ]


def test_cron_wraparound_day_range_and_seconds_step(family):
    rules = family.cron_span.parse_schedule("sat-mon@00:00..00:10/120s")
    assert rules == [{"days": (0, 5, 6), "start": 0, "end": 10, "step": 2}]
    assert family.cron_span.matches("sat-mon@00:00..00:10/120s", "SUN", 4) is True
    assert family.cron_span.matches("sat-mon@00:00..00:10/120s", "sun", 5) is False


def test_cron_matches_wildcard_and_bounds(family):
    spec = "*@23:50..23:59/3m"
    assert family.cron_span.matches(spec, "thu", 23 * 60 + 50) is True
    assert family.cron_span.matches(spec, "thu", 23 * 60 + 56) is True
    assert family.cron_span.matches(spec, "thu", 23 * 60 + 57) is False


def test_cron_next_match_same_day_and_week_wrap(family):
    spec = "tue@09:00..09:30/10m"
    assert family.cron_span.next_match(spec, "tue", 541) == ("tue", 550)
    assert family.cron_span.next_match(spec, "tue", 571) == ("tue", 540)
    assert family.cron_span.next_match("mon@06:00..06:00", "sun", 1400) == ("mon", 360)


def test_cron_overlaps_phase_alignment(family):
    assert family.cron_span.overlaps("mon@00:00..00:20/4m", "mon@00:02..00:20/6m") is True
    assert family.cron_span.overlaps("mon@00:00..00:20/4m", "mon@00:01..00:20/4m") is False
    assert family.cron_span.overlaps("mon@08:00..09:00", "tue@08:00..09:00") is False


def test_cron_rejects_invalid_rules_and_queries(family):
    for bad in ("", "mon@10:00..09:00", "mon@24:00..24:00", "mon@00:00..01:00/90s", "foo@00:00..00:10"):
        with pytest.raises(family.cron_span.SpecError):
            family.cron_span.parse_schedule(bad)
    with pytest.raises(family.cron_span.SpecError):
        family.cron_span.matches("*@00:00..00:10", "mon", True)
    with pytest.raises(family.cron_span.SpecError):
        family.cron_span.matches("*@00:00..00:10", "mon", 1440)


# ---------------------------------------------------------------------------
# 4. ver_constraint (7 tests)
# ---------------------------------------------------------------------------


def test_ver_spec_error_hierarchy(family):
    assert issubclass(family.ver_constraint.SpecError, ValueError)


def test_ver_parse_version_fields(family):
    parsed = family.ver_constraint.parse_version("2.10.4-rc.2.alpha+gpu-v1")
    assert parsed == {
        "major": 2,
        "minor": 10,
        "patch": 4,
        "pre": ("rc", 2, "alpha"),
        "channel": "gpu-v1",
    }


def test_ver_caret_and_tilde_ranges(family):
    sat = family.ver_constraint.satisfies
    assert sat("1.9.3", "^1.2.0") is True
    assert sat("2.0.0", "^1.2.0") is False
    assert sat("0.3.8", "^0.3.1") is True
    assert sat("0.4.0", "^0.3.1") is False
    assert sat("0.0.4", "^0.0.4") is True
    assert sat("0.0.5", "^0.0.4") is False
    assert sat("1.2.9", "~1.2.3") is True
    assert sat("1.3.0", "~1.2.3") is False


def test_ver_prerelease_gate_and_ordering(family):
    sat = family.ver_constraint.satisfies
    assert sat("2.0.0-alpha.1", ">=1.0.0") is False
    assert sat("2.0.0-alpha.2", ">=2.0.0-alpha.1 <2.0.0") is True
    assert sat("2.0.0-1", "<2.0.0-a") is True
    assert sat("2.0.0-beta.2", ">2.0.0-beta.10") is False


def test_ver_channel_filters_and_or_clauses(family):
    sat = family.ver_constraint.satisfies
    assert sat("1.2.0+cuda", ">=1.0+cuda") is True
    assert sat("1.2.0+cpu", ">=1.0+cuda") is False
    assert sat("1.2.0", ">=1.0+!") is True
    assert sat("1.2.0+cpu", ">=1.0+!") is False
    assert sat("3.0.1", "^1.0 || >=3.0.0 <4.0.0") is True


def test_ver_select_best_tie_breaking(family):
    versions = ["1.4.0+zeta", "1.4.0+alpha", "1.4.0", "1.3.9"]
    assert family.ver_constraint.select_best(versions, ">=1.0.0") == "1.4.0"
    assert family.ver_constraint.select_best(["1.4.0+zeta", "1.4.0+alpha"], ">=1.0.0") == "1.4.0+alpha"
    assert family.ver_constraint.select_best(["1.0.0"], ">=2.0.0") is None


def test_ver_rejects_invalid_versions_and_constraints(family):
    for bad_v in ("01.0.0", "1.2", "1.2.3 ", "1.2.3\n", "1.2.3+BAD", "1.2.3-01"):
        with pytest.raises(family.ver_constraint.SpecError):
            family.ver_constraint.parse_version(bad_v)
    for bad_c in ("", ">=1.0 || ", ">= 1.0", ">=1.2-rc1"):
        with pytest.raises(family.ver_constraint.SpecError):
            family.ver_constraint.satisfies("1.2.0", bad_c)
    with pytest.raises(family.ver_constraint.SpecError):
        family.ver_constraint.select_best("1.2.0", ">=1.0")


# ---------------------------------------------------------------------------
# 5. csv_schema (7 tests)
# ---------------------------------------------------------------------------


def test_csv_spec_error_hierarchy(family):
    assert issubclass(family.csv_schema.SpecError, ValueError)


def test_csv_parse_schema_defaults_and_nullable(family):
    sch = family.csv_schema.parse_schema("id:int, name:str?=anon, tags:list=a|b, ok:bool=true")
    assert sch == [
        {"name": "id", "type": "int", "nullable": False, "has_default": False, "default": None},
        {"name": "name", "type": "str", "nullable": True, "has_default": True, "default": "anon"},
        {"name": "tags", "type": "list", "nullable": False, "has_default": True, "default": ["a", "b"]},
        {"name": "ok", "type": "bool", "nullable": False, "has_default": True, "default": True},
    ]


def test_csv_parse_table_typed_rows_and_comments(family):
    table = (
        "# dataset header\n"
        "id:int, score:float?, flag:bool=false, tags:list\n"
        "1, 9.5, yes, red|blue\n"
        "# skip me\n"
        "2, NULL, , \n"
    )
    rows = family.csv_schema.parse_table(table)
    assert rows == [
        {"id": 1, "score": 9.5, "flag": True, "tags": ["red", "blue"]},
        {"id": 2, "score": None, "flag": False, "tags": []},
    ]


def test_csv_quoted_escapes_and_empty_quoted_string(family):
    table = (
        "k:str?=fallback, note:str\n"
        '"",\t"a\\"b\\nc\\,d"\t\n'
        ', 3\\" disk\n'
    )
    rows = family.csv_schema.parse_table(table)
    assert rows == [
        {"k": "", "note": 'a"b\nc,d'},
        {"k": "fallback", "note": '3\\" disk'},
    ]


def test_csv_custom_delim_and_escape(family):
    table = 'a:str; b:int\n"x^;y^"z"; 42\n'
    rows = family.csv_schema.parse_table(table, delim=";", escape="^")
    assert rows == [{"a": 'x;y"z', "b": 42}]


def test_csv_default_list_is_copied_per_row(family):
    table = "id:int, xs:list=a|b\n1,\n2,\n"
    rows = family.csv_schema.parse_table(table)
    rows[0]["xs"].append("c")
    assert rows[1]["xs"] == ["a", "b"]


def test_csv_rejects_bad_schema_and_rows(family):
    with pytest.raises(family.csv_schema.SpecError):
        family.csv_schema.parse_table("a:int, b:str\n1\n")
    with pytest.raises(family.csv_schema.SpecError):
        family.csv_schema.parse_table("a:int, b:str\n, ok\n")
    with pytest.raises(family.csv_schema.SpecError):
        family.csv_schema.parse_table("a:int\n1\n", delim=",", escape=",")
    for bad in ("a:int, a:str", "a : int", "a:int?=NULL"):
        with pytest.raises(family.csv_schema.SpecError):
            family.csv_schema.parse_schema(bad)


# ---------------------------------------------------------------------------
# 6. route_tmpl (7 tests)
# ---------------------------------------------------------------------------


def test_route_spec_error_hierarchy(family):
    assert issubclass(family.route_tmpl.SpecError, ValueError)


def test_route_typed_params_and_wildcard(family):
    res = family.route_tmpl.match_route("/v1/users/{id:int}/posts/{slug:slug}/{*rest}", "/v1/users/-7/posts/my-post-1/a/b/")
    assert res == {"params": {"id": -7, "slug": "my-post-1", "rest": "a/b"}, "query": {}}
    assert family.route_tmpl.match_route("/items/{code:hex}", "/items/deadBEEF") == {"params": {"code": "deadBEEF"}, "query": {}}
    assert family.route_tmpl.match_route("/items/{code:hex}", "/items/xyz") is None


def test_route_wildcard_empty_tail_and_root(family):
    assert family.route_tmpl.match_route("/", "/") == {"params": {}, "query": {}}
    assert family.route_tmpl.match_route("/files/{*path}", "/files/") == {"params": {"path": ""}, "query": {}}
    assert family.route_tmpl.match_route("/files/{*path}", "/files/a b") == {"params": {"path": "a b"}, "query": {}}


def test_route_query_constraints(family):
    pat = "/search?q&!debug&fmt=json&tag~py*"
    m = family.route_tmpl.match_route(pat, "/search?q=1&fmt=json&tag=python&extra=ok")
    assert m == {"params": {}, "query": {"q": "1", "fmt": "json", "tag": "python", "extra": "ok"}}
    assert family.route_tmpl.match_route(pat, "/search?q=1&debug=1&fmt=json&tag=python") is None
    assert family.route_tmpl.match_route(pat, "/search?q=1&fmt=xml&tag=python") is None
    assert family.route_tmpl.match_route("/a?k~x*", "/a?k=x*y") == {"params": {}, "query": {"k": "x*y"}}


def test_route_router_deterministic_precedence(family):
    r1 = family.route_tmpl.Router()
    r1.add("/api/{*rest}", "wild")
    r1.add("/api/{name}", "str")
    r1.add("/api/{id:int}", "int")
    r1.add("/api/health", "static")

    r2 = family.route_tmpl.Router()
    for pat, h in reversed([("/api/{*rest}", "wild"), ("/api/{name}", "str"), ("/api/{id:int}", "int"), ("/api/health", "static")]):
        r2.add(pat, h)

    for router in (r1, r2):
        assert router.resolve("/api/health")[0] == "static"
        assert router.resolve("/api/42")[0] == "int"
        assert router.resolve("/api/status")[0] == "str"
        assert router.resolve("/api/a/b")[0] == "wild"


def test_route_router_rejects_duplicate_canonical_pattern(family):
    r = family.route_tmpl.Router()
    r.add("/users/{id:int}/", "h1")
    with pytest.raises(family.route_tmpl.SpecError):
        r.add("/users/{id:int}", "h2")


def test_route_rejects_malformed_patterns_and_targets(family):
    for bad in ("no-leading-slash", "/a//b", "/{*a}/tail", "/{id:int}/{id:str}", "/a?", "/a?k\n"):
        with pytest.raises(family.route_tmpl.SpecError):
            family.route_tmpl.match_route(bad, "/a")
    with pytest.raises(family.route_tmpl.SpecError):
        family.route_tmpl.match_route("/a", "/a//b")
