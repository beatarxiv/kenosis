# Libraries

Each folder here is one library in the benchmark.

```text
libraries/<lib_id>/
├── metadata.json       # Public names, allowed modules, limits, license, origin, and the hash of the private tests
├── archive/            # The baseline (gen0_*) and every other entry. Existing entries never change
├── reference/          # The version whose behavior counts as correct (only for libraries written for this benchmark)
├── tests_public/       # The public tests, including the accepted Breaker tests
├── join.txt            # The library's own guide
├── status.json         # The leaderboard, which only the maintainer updates
└── history.jsonl       # The log of graded entries and accepted Breaker tests
```

A new test in `breakers/` targets the current leader. A test in `breakers/<candidate_id>/` targets a specific active entry. CI checks each proposed counterexample against the base branch without changing the leaderboard.

## The five libraries

- `mini_dsl_family`: six small languages that share one `basis.py`. Written for this benchmark (MIT License).
- `graphlib_nx`: graph algorithms in five files. Written for this benchmark, with repeated code left in the baseline (MIT License).
- `statistics_core`: part of the `statistics` module of CPython 3.13 (PSF License v2, see [`LICENSING.md`](../LICENSING.md)).
- `ipaddress_core`: part of the `ipaddress` module of CPython 3.13 (PSF License v2, see [`LICENSING.md`](../LICENSING.md)).
- `difflib_core`: part of the `difflib` module of CPython 3.13 (PSF License v2, see [`LICENSING.md`](../LICENSING.md)).

The last three have no `reference/` folder. Their reference is the module in Python's own standard library.

To propose a library, scaffold it with `python3 -m kolmolib pose <lib_id> --title "<Title>"`, then open an issue. The maintainer adds the private tests, their hash, `status.json` and `history.jsonl`.

## Keep private files out

Nothing in `libraries/` may mention, import or copy anything from `heldout/`. To check, build the site with `python3 scripts/build_site.py`, then run `python3 scripts/check_public.py --check-site`.
