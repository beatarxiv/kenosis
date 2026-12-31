# `mini_dsl_family` — Public Specifications (6 Training Mini-Languages)

All 6 member modules (`kv_stencil.py`, `tag_filter.py`, `cron_span.py`, `ver_constraint.py`, `csv_schema.py`, `route_tmpl.py`) and the shared `basis.py` are pure Python (stdlib only).

Allowed imports: `basis` (from member modules), `__future__`, `collections`, `functools`, `itertools`, `math`, `re`, `string`, `typing`.

Every member module MUST expose `SpecError` (`issubclass(SpecError, ValueError)`, either defined locally or imported from `basis`) and raise `SpecError` on all invalid syntax, invalid types, or contract violations.

This document is the contract. Where `reference/` does something else, the reference is wrong.

## Terms used by all six languages

- **Whitespace** is any character for which `str.isspace()` is true. Tabs and no-break spaces count.
- A **digit** is one of `0` to `9`.
- A **pattern** such as `[a-z][a-z0-9_-]*` has to match the whole text it describes. A version followed by a newline is not a version.
- **Case-insensitive** text is compared after `str.lower()`.
- A **strict int** is an optional `+` or `-`, then digits, with single underscores allowed between digits (`1_000`). Leading zeros are allowed. Whitespace around it is ignored.
- A **finite float** is any text that Python's `float()` accepts, if the result is finite. So `1e3`, `.5` and `1_000.5` are fine, and `nan`, `inf` and `1e999` are not.
- A **strict bool** is `true`, `yes`, `on` or `1` for `True`, and `false`, `no`, `off` or `0` for `False`, case-insensitive. Whitespace around it is ignored.
- A **quoted string** (`kv_stencil`, `tag_filter`) starts with `"` and ends at the next `"` that is not escaped. The escapes are `\"`, `\\`, `\n` (newline) and `\t` (tab). Any other escape or a missing closing `"` raises `SpecError`. Every other character stands for itself.
- A **glob** (`tag_filter`, `route_tmpl`) has to match the whole text. `*` matches 0+ characters and `?` exactly 1, newlines included. Every other character matches only itself.
- **Arguments**: an argument that does not have the type in the signature raises `SpecError`. No function changes its arguments.
- **Calls are independent.** Equal arguments give equal results, whatever a caller has done to an earlier result.
- **Limits**: input that runs into a limit of Python itself is outside this contract. That means integers of more than 4,300 digits, and filters with more than 100 predicates or nested more than 50 deep.

---

## 1. `kv_stencil` — Typed Indented Key-Value Config

### Public API
- `SpecError` (`issubclass(SpecError, ValueError)`)
- `parse_stencil(text: str) -> dict`
- `get_path(doc: dict, dotted_key: str, default=...)` — returns value at `dotted_key`; if missing, returns `default` when provided, otherwise raises `SpecError`.

### Syntax & Semantics
- Lines are separated by `\n` (trailing `\r` stripped). No other character ends a line, so a `\r` or `\u2028` inside a line is part of its text.
- A `#` outside double quotes starts a comment, which runs to the end of the line. A `"` anywhere in a line opens double quotes. They last until the next `"` that is not escaped with `\`, or until the end of the line.
- Blank lines (empty or all whitespace) and lines that hold only a comment are ignored.
- The **indentation** of a line is the run of spaces (U+0020) and tabs it starts with. A tab in it raises `SpecError`, on a comment line too, but not on a blank line. Whitespace at either end of the rest of the line is ignored.
- **Section headers**: `[a.b]` at indent `0` (trailing comment allowed), with no whitespace inside the brackets. Each segment matches `[A-Za-z_][A-Za-z0-9_-]*`. Resets the active section path to `["a", "b"]` and indent stack to `[0]`. Creates intermediate dicts if needed and adds to the ones that exist; raises `SpecError` if an existing non-dict blocks the path.
- **Indentation blocks**: `<key>:` (no `=`, no whitespace before the `:`, nothing except optional `#` comment after it) opens a nested dict under the current active path. Subsequent lines with strictly greater indentation belong to this block. If there are none, the dict stays empty. Dedenting pops the indent stack and MUST land on a previously opened indent level (else `SpecError`). A line indented deeper than the current level raises `SpecError` unless it is the first line of a block. A block header cannot have a typed suffix (`:i`, etc.) and cannot duplicate an existing key in the same dict.
- **Key-value assignments**: `<key>[:<type>] = <value>`. The first `=` separates the two sides. Whitespace around it is optional, and there is none between `<key>`, `:` and `<type>`.
  - `<key>` matches `[A-Za-z_][A-Za-z0-9_-]*`. Duplicate keys in the same dict raise `SpecError`.
  - Typed suffixes:
    - *(none)* -> `str`: if value starts with `"`, it is a quoted string, and no text may follow it except a comment. Otherwise it is the text as written, without the comment and surrounding whitespace. It may be empty.
    - `:i` -> strict int.
    - `:f` -> finite float.
    - `:b` -> strict bool.
    - `:l` -> list literal `[item1, item2, ...]`, a list of `str`: empty `[]` -> `[]`; items separated by `,` (outside quotes); whitespace around an item is ignored; each item is either a quoted string (unescaped) or a non-empty bare token with no `"` in it; trailing commas, empty items, or a missing `[` or `]` raise `SpecError`.
    - Any other `:suffix` raises `SpecError`, including an empty one (`key: = value`).
- **`get_path`** splits `dotted_key` on `.` and looks up one segment after another. An empty segment raises `SpecError`, even with a `default`, and so does a `doc` that is not a dict. A segment is missing if the value reached so far is not a dict or lacks that key.

---

## 2. `tag_filter` — Boolean Query DSL

### Public API
- `SpecError` (`issubclass(SpecError, ValueError)`)
- `compile_filter(expr: str) -> Callable[[dict], bool]`
- `match_filter(expr: str, record: dict) -> bool`
- `filter_records(expr: str, records: list[dict]) -> list[dict]` — the matching records, in their original order.

### Syntax & Semantics
- Boolean grammar (precedence low -> high):
  - `expr := or_expr`
  - `or_expr := and_expr ('OR' and_expr)*`
  - `and_expr := not_expr ('AND' not_expr)*`
  - `not_expr := 'NOT' not_expr | primary`
  - `primary := '(' expr ')' | predicate`
- Whitespace between tokens is ignored. It is needed only where two words would run together, so `(a=1)AND(b=2)` is valid.
- `AND`, `OR`, `NOT` are strictly uppercase keywords and cannot be used as field names, though a dotted field can have one as a segment (`a.NOT`). They can be values: `state=OR` is a predicate.
- **Predicate**: `<field> <op> <value>` (whitespace optional around `<op>`).
  - `<field>`: dotted identifier segments `[A-Za-z_][A-Za-z0-9_-]*` separated by `.`. Resolves nested dicts; if any segment is missing or parent is not a dict, the field value is `MISSING`. A record that is not a dict has no fields, so all of them are `MISSING`.
  - `<op>`: one of `=`, `!=`, `~`, `!~`, `<`, `<=`, `>`, `>=`.
  - `<value>`: either a quoted string or a bare token (1+ non-whitespace chars excluding `(`, `)`, `"`, `=`, `!`, `<`, `>`, `~`).
- **Evaluation**:
  - To compare numerically is to compare the field with the finite float that `<value>` stands for, as Python compares an `int` or `float` with a `float`. A large `int` is not rounded first.
  - For `<`, `<=`, `>`, `>=`: `<value>` MUST parse as a finite float at compile time (else `SpecError`, even if quoted). At runtime, if field is `MISSING`, `None`, `bool`, or not an `int` or `float`, return `False`; else compare numerically.
  - For `=` / `!=`: if field is `MISSING` or `None`, `=` is `False` and `!=` is `True`. If field is `bool`, compare `("true" if val else "false") == v.lower()`. If field is `int`/`float` and `<value>` was unquoted and parses as finite float, compare numerically; otherwise compare `str(val) == v`.
  - For `~` / `!~`: glob match of `str(val)` against pattern `v`. If field is `MISSING` or `None`, `~` is `False` and `!~` is `True`.
- Empty expression, trailing tokens, unbalanced parens, or malformed predicates raise `SpecError`.

---

## 3. `cron_span` — Schedule-Range Parser

### Public API
- `SpecError` (`issubclass(SpecError, ValueError)`)
- `parse_schedule(spec: str) -> list[dict]`
- `matches(spec: str, day: str, minute_of_day: int) -> bool`
- `next_match(spec: str, day: str, minute_of_day: int) -> tuple[str, int] | None`
- `overlaps(spec_a: str, spec_b: str) -> bool`

### Syntax & Semantics
- Weekdays: `mon=0`, `tue=1`, `wed=2`, `thu=3`, `fri=4`, `sat=5`, `sun=6` (case-insensitive).
- A schedule is a non-empty comma-separated list of rules (empty spec or empty rule raises `SpecError`).
- Rule syntax: `<day_spec>@<HH:MM>..<HH:MM>[/<step>]` (whitespace around a rule is ignored; whitespace inside a rule raises `SpecError`).
  - `<day_spec>`: `+`-separated non-empty day items. Each item is `*` (all 7 days), a single weekday (`mon`), or a range `d1-d2` (inclusive; wrap-around allowed, e.g. `fri-mon` -> `fri,sat,sun,mon`, and `mon-mon` -> `mon`).
  - `<HH:MM>`: exactly two digits for hour (`00`..`23`) and two digits for minute (`00`..`59`). Start minute `s = HH*60 + MM`, end minute `e = HH*60 + MM`. Must satisfy `s <= e` (else `SpecError`).
  - Optional `/<step>`: positive integer (1+ digits, leading zeros allowed) followed by unit `s`, `m`, or `h` in lower case (`step > 0`). Unit `s` must be a positive multiple of `60` (converts to minutes); `m` is minutes; `h` is `60 * n` minutes. Default step if omitted is `1` minute.
- `parse_schedule(spec)` returns `[{"days": tuple_of_sorted_day_ints, "start": s, "end": e, "step": step_min}, ...]`, one dict per rule, in order.
- A `(day_idx, minute)` matches a rule iff `day_idx in rule["days"]`, `start <= minute <= end`, and `(minute - start) % step == 0`.
- `matches(spec, day, minute_of_day)`: validates `day` (valid weekday name, case-insensitive, no whitespace) and `minute_of_day` (`isinstance(minute_of_day, int)` and not `bool`, `0 <= minute_of_day < 1440`), else raises `SpecError`.
- `next_match(spec, day, minute_of_day)`: validates `day` and `minute_of_day`; finds the earliest `(day_name_lowercase, minute)` at or after `(day, minute_of_day)` wrapping forward up to 7 days around the week. An earlier minute of the same weekday is almost a week away, so it comes last.
- `overlaps(spec_a, spec_b)`: returns `True` iff there exists any `(day_idx, minute)` matching both `spec_a` and `spec_b`.

---

## 4. `ver_constraint` — Semantic Version & Channel Constraint Matcher

### Public API
- `SpecError` (`issubclass(SpecError, ValueError)`)
- `parse_version(text: str) -> dict`
- `satisfies(version: str, constraint: str) -> bool`
- `select_best(versions: list[str], constraint: str) -> str | None`

How a parsed constraint is represented is private to each entry. No public function returns one.

### Syntax & Semantics
- **Version format**: `MAJOR.MINOR.PATCH[-PRERELEASE][+CHANNEL]` (non-empty, no leading/trailing/internal whitespace).
  - `MAJOR`, `MINOR`, `PATCH`: non-negative base-10 integers without leading zeros (except `"0"`).
  - Optional `-PRERELEASE`: dot-separated non-empty `[A-Za-z0-9]+` identifiers. Pure-digit identifiers cannot have leading zeros (except `"0"`), and compare numerically; alphanumeric identifiers compare lexicographically (by code point); numeric < alphanumeric. If one prerelease is the beginning of the other, the shorter one is lower. Pre-release < release for the same `(M, m, p)`.
  - Optional `+CHANNEL`: `[a-z][a-z0-9_-]*` (e.g., `+gpu`, `+cpu-x86`). It takes no part in the ordering.
  - `parse_version` returns `{"major": int, "minor": int, "patch": int, "pre": tuple[int|str, ...], "channel": str | None}`.
- **Constraint format**:
  - `||`-separated OR clauses (at least 1 clause, no empty clause).
  - Each clause is a whitespace-separated sequence of 1+ AND atoms. An atom has no whitespace inside, so `>= 1.0` raises `SpecError`.
  - Atom: `[op]<partial_ver>[+<channel_spec>]`
    - `op` in `{"=", "!=", "<", "<=", ">", ">=", "^", "~"}` (default `"="`).
    - `<partial_ver>`: 1, 2, or 3 dot-separated non-negative ints (no leading zeros except `"0"`), optional `-PRERELEASE` allowed ONLY when all 3 parts are present.
    - Optional `+<channel_spec>`: either `+!` (candidate must have `channel is None`) or `+<chan>` (`[a-z][a-z0-9_-]*`, candidate must have exact `channel == chan`). If omitted, any channel matches.
  - **Operator semantics** (ranges use the version ordering above, so `2.0.0-rc` is below `2.0.0` and inside `^1.2`):
    - `=M` -> `>=M.0.0 <(M+1).0.0`; `=M.m` -> `>=M.m.0 <M.(m+1).0`; `=M.m.p[-pre]` -> exact `(M, m, p, pre)` equality.
    - `!=` -> negation of `=` on version core/pre, AND if `+chan`/`+!` is given, candidate matches the channel filter.
    - `<`, `<=`, `>`, `>=`: missing minor/patch default to `0` (`<2` -> `<2.0.0`, `>=1.2` -> `>=1.2.0`), compared using standard version ordering.
    - `^` (caret): `^M.m.p` -> if `M > 0`: `[M.m.p, (M+1).0.0)`; elif `m > 0`: `[0.m.p, 0.(m+1).0)`; else: `[0.0.p, 0.0.(p+1))`. Partial `^M.m` -> `^M.m.0`; `^M` -> `[M.0.0, (M+1).0.0)` (even when `M == 0`).
    - `~` (tilde): `~M.m.p` or `~M.m` -> `[M.m.(p or 0), M.(m+1).0)`; `~M` -> `[M.0.0, (M+1).0.0)`.
    - A `-PRERELEASE` after `^` or `~` belongs to the lower bound: `^1.2.3-rc` -> `[1.2.3-rc, 2.0.0)`.
  - **Pre-release gate**: A candidate version with non-empty `pre` satisfies an AND-clause ONLY IF at least one atom in that clause explicitly specifies a `-pre` with the same `(major, minor, patch)`.
- `select_best(versions, constraint)`: validates `constraint` and every version in `versions` (raising `SpecError` on any invalid version/constraint); returns the highest satisfying version string, breaking ties (same core+pre, different channels) by preferring `channel is None` first, then lexicographically smallest channel name; returns `None` if none satisfy.

---

## 5. `csv_schema` — Typed Delimited-Table Parser

### Public API
- `SpecError` (`issubclass(SpecError, ValueError)`)
- `parse_schema(header: str, delim: str = ",") -> list[dict]`
- `parse_table(text: str, delim: str = ",", escape: str = "\\") -> list[dict]`

### Syntax & Semantics
- `delim` and `escape` must each be a single character, distinct from each other, from `"`, and from `\n`/`\r` (else `SpecError`). `parse_schema` has no `escape`, so its `delim` can be a backslash.
- Lines are separated by `\n`, `\r\n` or `\r`, even inside quotes. Blank lines (empty or all whitespace) and lines whose first non-whitespace char is `#` are skipped, before the header and after it.
- **Header schema**: first line of `text` that is not skipped (if none exists, raise `SpecError`).
  - Columns separated by `delim`; quotes and `escape` have no special meaning in the header. Each column spec: `<name>:<type>[?][=<default>]`. Whitespace around a column spec is trimmed, and there is none inside it except in the default.
  - `<name>`: `[A-Za-z_][A-Za-z0-9_]*`, unique across columns.
  - `<type>`: one of `str`, `int`, `float`, `bool`, `list`.
  - `?`: marks column nullable (`nullable: True`).
  - `=<default>`: default value, all the text after the first `=`, coerced according to `<type>` by the last rule of cell coercion below (invalid default raises `SpecError`). `NULL` means nothing special here, so `a:int?=NULL` raises `SpecError`.
  - `parse_schema` returns `[{"name": str, "type": str, "nullable": bool, "has_default": bool, "default": Any}, ...]`. `default` is `None` if the column has none.
- **Delimited row parsing**:
  - Fields separated by `delim`, even if `delim` is itself whitespace. Any other whitespace around a field is ignored. Each field is either:
    - **Quoted**: starts with `"`, ends with unescaped `"`. Inside quotes, `escape` introduces escapes: `<esc>"` -> `"`, `<esc><esc>` -> `<esc>`, `<esc><delim>` -> `<delim>`, and otherwise `<esc>n` -> `\n`, `<esc>t` -> `\t`. Any other escape sequence, unclosed quote, or text after the closing quote raise `SpecError`.
    - **Unquoted**: raw text up to `delim`. A `"` in it raises `SpecError` unless `escape` comes right before it. The text stays as written, `escape` included.
  - Every data row MUST have `len(fields) == len(schema)` (else `SpecError`).
- **Cell coercion**:
  - If unquoted and cell == `""`:
    - if `has_default`: use `default` (fresh copy if list)
    - elif `nullable`: `None`
    - elif `type == "list"`: `[]`
    - else: raise `SpecError`.
  - If unquoted and cell == `"NULL"` and `nullable`: `None`.
  - Otherwise coerce according to `type`:
    - `str`: exact string (empty quoted `""` -> `""`, even if nullable/has_default).
    - `int`: strict int.
    - `float`: finite float.
    - `bool`: strict bool.
    - `list`: split cell on `|` into list of trimmed non-empty strings (empty quoted `""` -> `[]`).

---

## 6. `route_tmpl` — URL/Path Template Compiler & Matcher

### Public API
- `SpecError` (`issubclass(SpecError, ValueError)`)
- `match_route(pattern: str, target: str) -> dict | None`
- `Router`:
  - `add(self, pattern: str, handler: Any) -> None`
  - `resolve(self, target: str) -> tuple[Any, dict] | None`

How a compiled pattern is represented is private to each entry. No public function returns one.

### Syntax & Semantics
- **Pattern format**: `<path_pattern>[?<query_constraints>]`, separated by the first `?`.
  - `<path_pattern>` MUST start with `/`, contain no whitespace, and contain no empty interior segments (`//` raises `SpecError`). Trailing `/` (except for root `/`) is normalized away.
  - Segment kinds:
    - Static: matches `[A-Za-z0-9._-]+`.
    - Parameter `{name}` or `{name:type}`: `name` matches `[A-Za-z_][A-Za-z0-9_]*`, `type` in `{"str", "int", "slug", "hex"}` (default `"str"`).
      - `str`: any non-empty segment.
      - `int`: strict base-10 integer (optional leading `-`, digits only), coerced to `int`.
      - `slug`: `[a-z0-9]+(?:-[a-z0-9]+)*`.
      - `hex`: 1+ hex digits `[0-9a-fA-F]+`.
    - Wildcard `{*name}`: MUST be the final segment; matches 0 or more remaining segments joined by `/` (`""` if 0 remaining).
    - Duplicate parameter names in the same route raise `SpecError`.
  - Optional `?<query_constraints>`: `&`-separated non-empty constraints:
    - `k` -> key `k` must be present in target query string.
    - `!k` -> key `k` must NOT be present in target query string.
    - `k=val` -> key `k` must be present and equal `val`.
    - `k~glob` -> key `k` must be present and match `*`/`?` glob `glob`.
    - Key `k` must match `[A-Za-z_][A-Za-z0-9_.-]*`. It ends at the first `=` or `~`, so `k=a~b` asks for the value `a~b`. `val` and `glob` run up to the next `&`. They may be empty and may contain whitespace.
  - The **canonical pattern** is the pattern as written, without the trailing `/` of its path. `/a/?k` becomes `/a?k`. `/{x}` and `/{x:str}` stay different.
- **Target format**: `<path>[?<query>]`, separated by the first `?`. `<path>` must start with `/`, no `//` (else `SpecError`). It may contain any other character. Trailing `/` (except `/`) is normalized. Query string parses `&`-separated `k=v`, split at the first `=` (or bare `k` -> `""`), into `dict[str, str]` (last value wins on duplicate key). Empty items (`a&&b`) are skipped. Nothing is percent-decoded.
- `match_route(pattern, target)` returns `{"params": {...}, "query": {...}}` on match, else `None`. `query` holds the whole query string of the target.
- **`Router` precedence** (deterministic, independent of insertion order):
  - Adding a duplicate canonical pattern raises `SpecError`.
  - Among all matching routes for `target`, choose the route maximizing:
    1. Number of leading static segments
    2. Total number of static segments
    3. `1` if non-wildcard else `0`
    4. Number of typed non-`str` parameters (`int`, `slug`, `hex`)
    5. Number of query constraints
    6. Lexicographically smallest canonical pattern on ties.
  - `resolve(target)` returns `(handler, {"params": ..., "query": ...})` or `None`.
