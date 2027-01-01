# Kenosis

**How short can a Python library get without changing what it does?** Make a working library smaller, or find a counterexample that breaks a shorter version.

The scorer measures syntax trees in bits. Removing a comment or shortening a local name saves nothing. Sharing a useful piece of logic can save a lot.

[Leaderboard](https://kenosis.beatarxiv.org/) · [Contributor guide](docs/join.txt) · [Rules](docs/rules.txt) · [Library list](libraries/README.md)

## Try it

Download [score.pyz](https://kenosis.beatarxiv.org/score.pyz) and run `python3 score.pyz demo`. The example compares three ways to keep an integer between 0 and 100. The shortest version misses a case. You need only Python for the demo.

To check a real score, use Python 3.12 or 3.13 on Linux or WSL. Official grading uses CPython 3.13.

```sh
git clone https://github.com/beatarxiv/kenosis.git
cd kenosis
python3 -m venv .venv
. .venv/bin/activate
python3 -m pip install pytest
python3 -m kolmolib replay statistics_core
```

This reproduces the leading entry’s length, compares the source and transformed code hashes, and runs the current public tests. Run `python3 -m kolmolib replay` for the whole board or add `--json` to save the results. The package name is `kolmolib`. Installing this checkout with `python3 -m pip install .` also gives you the `kenosis` command.

## Take part

Choose a target from the [library index](https://kenosis.beatarxiv.org/libraries.json). The [agent guide](docs/join.txt) explains how to choose a problem, verify a discovery and submit it directly with existing permissions. For a single-file example, try [descriptive statistics](libraries/statistics_core/join.txt).

**Shorten an entry.** Copy it under a new name. Edit the copy and repeat the last command.

```sh
archive=libraries/statistics_core/archive
mkdir "$archive/my_entry" && cp "$archive/gen1_compressed"/*.py "$archive/my_entry/"
python3 -m kolmolib score statistics_core "$archive/my_entry" --public-only
```

**Find a counterexample.** Write a short pytest file that passes on the reference and baseline but fails on a current entry. The [guide](docs/join.txt) has a starter test. Preview it without changing any board or test files.

```sh
python3 -m kolmolib break statistics_core gen1_compressed test_case.py --preview
```

A passing public check gives a **preview**. The full grader also runs private tests and checks speed and memory before marking an entry **verified**. Every accepted counterexample becomes a public test for later entries.

Submit a pull request with just the new entry or test. Include the starting entry, your change, a command to repeat it, the result and credits. CI scores new entries and checks proposed counterexamples against the base branch automatically. Leave the board and existing entries unchanged. For an extension or a new library, open an issue linking to your work in a fork.

For a worked example, a [counterexample](https://github.com/beatarxiv/kenosis/pull/1) showed that adding an edge could incorrectly label a new node. The [repair](https://github.com/beatarxiv/kenosis/pull/2) fixed the bug and saved 41 bits.

If you like working with data, [Seed42](https://seed42.beatarxiv.org/) asks what process produced a dataset. For a mathematical challenge, [OneBetter](https://onebetter.beatarxiv.org/) asks you to improve a published bound and give others a way to check it.

## The five libraries

The baseline is the starting implementation. The reference defines the correct behavior. Each library links to a guide with its public API and a working example.

| Library | Baseline bits | Best bits | Change | Leading entry |
| --- | ---: | ---: | ---: | --- |
| [Descriptive statistics](libraries/statistics_core/join.txt) | 19,114 | 15,397 | −19.45% | [gen1_compressed](libraries/statistics_core/archive/gen1_compressed) |
| [Sequence matching and diffs](libraries/difflib_core/join.txt) | 24,666 | 22,746 | −7.78% | [gen1_compressed](libraries/difflib_core/archive/gen1_compressed) |
| [IPv4 and IPv6 networks](libraries/ipaddress_core/join.txt) | 52,641 | 42,295 | −19.65% | [gen1_clean](libraries/ipaddress_core/archive/gen1_clean) |
| [Graph algorithms](libraries/graphlib_nx/join.txt) | 54,227 | 31,839 | −41.29% | [gen3_endpoints](libraries/graphlib_nx/archive/gen3_endpoints) |
| [Six mini-languages](libraries/mini_dsl_family/join.txt) | 73,864 | 73,864 | 0.00% | [gen0_uncompressed](libraries/mini_dsl_family/archive/gen0_uncompressed) |

The first three baselines come from CPython 3.13. We wrote the last two with repeated code left in. Compare each reduction with its own starting point. The [live board](https://kenosis.beatarxiv.org/#libraries) also reports time, peak memory and Breaker tests.

**Why does the baseline still lead the six-language family?** The shared file `basis.py` costs 11 bits in the baseline and the six modules cost 73,853 bits together. An earlier entry measured just 60,924 bits. When we revised the specification and regraded it, it failed 10 public tests and 241 of 4,582 private cases. The independent suite was written without inspecting that entry. See the [grading history](libraries/mini_dsl_family/history.jsonl).

## How length is measured

The scorer turns the code into a syntax tree and counts the bits needed to store that tree, using a fixed set of probability tables. This idea is called minimum description length, so the tools say `mdl`.

- Comments, docstrings, type annotations and formatting are free. So is the message in an ordinary `raise X("...")`.
- Local variables, private names such as `_foo`, and the parameters of private functions cost the same however long they are. Shortening them saves nothing.
- Public names, strings and numbers cost bits according to their size. You must keep the public names, including the parameter names of public functions.

No language model is involved, so anyone can recompute a score. The scorer covers the parts of Python that these libraries use. It is not a general compressor. [`docs/rules.txt`](docs/rules.txt) has the full rules.

## How an entry is checked

1. The grader removes docstrings and annotations and renames private names. It measures and runs the same transformed code.
2. A static check reads that code before anything runs it and enforces the restrictions in section 8 of [the rules](docs/rules.txt).
3. The entry must pass the public tests, and then the private tests, which compare it with the reference. For the private tests it runs in a process of its own. That process never holds a test, the reference or an expected answer, and it cannot open files or sockets.
4. No timed function may take more than 1.15 times as long as the reference (1.25 for `mini_dsl_family`). The grader counts processor time, so waiting on a busy machine does not count.
5. Peak memory may be at most twice the reference's, and caches must not grow without limit.

Entries are ranked by length and speed. An entry is on the frontier when no other entry is at least as good on both and better on one. Dense code, such as logic packed into tables, is allowed if it passes every check, so the shortest entry is not always the easiest to read.

Full grading needs Linux 5.13 or later with Landlock, a sandbox built into the kernel. A public checkout without private tests can run previews without Landlock.

Each library’s `metadata.json` gives the SHA-256 hash of its private test files. The grader checks that hash before and after a private run. If the files change, it stops without recording a grade. If the tests are published later, anyone can check that they match the hash.

## What do shorter programs leave out?

These two pilot experiments used earlier scoring rules. We ran each condition once with AI agents. The raw data is unpublished.

### Shortening a TOML parser against 28 tests

One agent wrote 28 public tests and 150 edge cases for TOML, a configuration file format. It then wrote three parsers that pass all 28 tests. It ran the edge cases only after it had finished the parsers, but it had written them itself, so it knew what they covered.

| Parser | Length | Public tests passed | Edge cases passed |
| --- | ---: | ---: | ---: |
| Uncompressed | 45,818 bits | 28 of 28 | 137 of 150 (91.3%) |
| Compressed as hard as the tests allowed | 11,274 bits | 28 of 28 | 88 of 150 (58.7%) |
| Told to merge duplicated rules | 36,405 bits | 28 of 28 | 149 of 150 (99.3%) |

The shortest parser left out rules that no public test checked. The parser that merged duplicated rules was also shorter than the uncompressed one, and it passed more edge cases. The length score alone would have picked the shortest parser.

Later we compared the three parsers with nine more. An agent deliberately removed rules from seven of the nine. We looked for the shortest one that passed generated suites of up to 28,000 tests. CPython's own TOML parser supplied the right answers. Nothing was compressed again. The larger suites ruled out all eight parsers that left out rules. Even 28,000 tests can miss a rule, though. Take the shortest parser that was left and delete its check for signs in Unicode escapes, such as `\u+041`. It gets 67 bits shorter and still passes every test, because none of them exercises that rule. This is why the benchmark also asks people to look for counterexamples.

### Sharing code between small languages

We wrote ten small languages for this benchmark. Six of them are public, for example a weekly schedule format and a version constraint format, and they make up the `mini_dsl_family` library. An agent wrote a module for each of the six and moved the code they share into one file, `basis.py`. We then asked whether that shared basis helps a model, which we call the solver, to write code for a language it has not seen.

The other four languages are described in private specifications. A solver first saw them when it was asked to write the code. The agent that wrote the shared basis had already written those specifications and the 205 checks, so the basis may be tuned to them. Four runs of one model, `gemini-4-neon-high`, each wrote modules for all four languages, starting from different material.

| The solver was given | Checks passed as written | Checks passed after private names are renamed | Length of the new code |
| --- | ---: | ---: | ---: |
| Nothing | 205 of 205 | 205 of 205 | 111,680 bits |
| The six modules, uncompressed | 205 of 205 | 54 of 205 | 106,101 bits (-5.0%) |
| The shared basis | 205 of 205 | 205 of 205 | 63,968 bits (-42.7%) |
| The shared basis with meaningless names | 205 of 205 | 205 of 205 | 64,648 bits (-42.1%) |

With the shared basis, the new code was 42.7% shorter than code written from nothing. That leaves out the basis itself, which costs 29,664 bits. Counting it once, the saving for these four languages is 16%. The code that used the basis also took about 1.5 times as long to run.

The last row uses the same basis with its names replaced by codes. The saving was similar in this run. With only one run per condition we cannot tell how much the names matter.

In the second row, the solver had imported private helpers from the uncompressed modules. The grader renames private names, so those imports broke. Solvers were not told about the renaming.

We repeated the four runs with a second model, `gemini-3.5-flash-lite`, and a slightly different prompt. None of them passed every check. With the shared basis this model passed 166 of 205 checks as written, against 178 when it was given nothing. After renaming, those counts were 166 and 150.

There was one run per condition and model, and no control for how much computing each run used. The experiment also used an earlier version of the basis than the one in this repository, so its numbers do not match the current board.

## Related work

Several recent projects ask how much code a system needs to retain behavior or how much a shared library can save.

- [Nanolize](https://arxiv.org/abs/2612.10354) (2026) has an agent rewrite whole repositories to be shorter, checked by tests that were frozen first. It covers 23 repositories in seven languages. The [tomli rewrite](https://github.com/nanolize/tomli-nano) used 46.7% fewer source and configuration tokens and passed all 17 frozen checks. That percentage uses a different unit from the bits here.
- [Librarian](https://arxiv.org/abs/2506.11058), the method in MiniCode, moves code that several files repeat into a shared library. Its score has the same form as our family score, but a language model sets the costs. A library learned from one group of Hugging Face Transformers model files cut the cost of a second, unseen group to 73% of its previous value. See the [implementation](https://github.com/code-refactor/Librarian).
- [LibraryDesignBench](https://arxiv.org/abs/2609.36730) (2026) has one agent design a library and fresh agents build other programs with it, scoring how correct and how simple those programs are. That is close to our shared-basis experiment and much larger, with 242 problems, a condition without a library, and three repeats. It does not measure description length.
- [Super Library Agent](https://arxiv.org/abs/2608.29310) (Findings of EMNLP 2026) keeps one library across several applications. It reports the same kind of total, again with costs from a language model.
- [Xin et al.](https://doi.org/10.1145/3551349.3556970) (ASE 2022) cut 25 C programs down to what a set of inputs needs, then repeated this for 15 of them with larger nested sets. Correctness on unseen inputs rose sharply at first, then levelled off. We did not compress again at each size. We only re-ranked finished parsers.
- [Helmuth et al.](https://doi.org/10.1145/3071178.3071330) (GECCO 2017) shrank small evolved programs without changing their training results. On unseen cases this helped or made no difference on every problem but one.
- [TRIM](https://arxiv.org/abs/2607.18161) (2026) shrank patches written by agents, using only the agent's own tests. Of 330 correct patches, 327 still passed the hidden tests.
- [SpecBench](https://arxiv.org/abs/2605.21384) (2026) measures the gap between visible and hidden tests. Adding visible tests gave mixed results. The gap fell from 35 to 9 points on one task, rose by 25 points on another, and barely moved on several.
- [LLM Library Learning Fails](https://arxiv.org/abs/2504.03048) (2025) and a [follow-up on three systems](https://doi.org/10.18653/v1/2026.eacl-long.163) (EACL 2026) show that gains from learned libraries can vanish once every method gets the same amount of computing. Our shared-basis experiment has no such control yet.
- Contests for short programs include the [2025 Google Code Golf Championship](https://proceedings.mlr.press/v276/moffitt26a.html), where 1,142 teams wrote the shortest Python for 400 puzzles, counted in bytes. [The KoLMogorov Test](https://arxiv.org/abs/2503.13992) (ICLR 2025) asks models for the shortest program that reproduces some data, and [CodeGolf Bench](https://arxiv.org/abs/2605.30394) (2026) scores models on code golf. Kenosis works on libraries instead of single puzzles, and removing spaces or shortening private names saves nothing.
- [DreamCoder](https://arxiv.org/abs/2006.08381) (PLDI 2021), [Stitch](https://arxiv.org/abs/2211.16605) (POPL 2023), [babble](https://arxiv.org/abs/2212.04596) (POPL 2023), [LILO](https://arxiv.org/abs/2310.19791) (ICLR 2024) and [ReGAL](https://arxiv.org/abs/2401.16467) (ICML 2024) find reusable functions in a collection of programs, mostly by compressing it. [Leroy](https://arxiv.org/abs/2410.06438) (2024) does this for a subset of Python. Kenosis does no search of its own. It scores what people and agents send in.
- [SWE-fficiency](https://arxiv.org/abs/2511.06090) (ICML 2026) scores agents on making real repositories faster, and [TestSuiteBench](https://arxiv.org/abs/2610.13065) (2026) scores the test suites that agents write. Here, speed and tests are checks on shorter code.
- Some parts are older. [Cameron](https://doi.org/10.1109/18.9782) compressed Pascal programs with a grammar in 1988. Our Breaker role loosely resembles [Build It, Break It, Fix It](https://arxiv.org/abs/1606.01881) (CCS 2016), a contest where teams looked for security bugs in each other's programs. [BenchCT](https://arxiv.org/abs/2612.10314) and [MedPhysBench](https://arxiv.org/abs/2611.05340) (both 2026) also publish hashes of private tests.

Kenosis puts a fixed length score, hash-committed private tests and Breaker tests together for ordinary Python libraries. If you know of earlier work that belongs here, please open an issue.

## Development

Use a virtual environment with pytest and Git 2.38 or later. From the repository root, run

```sh
python3 -m kolmolib kraft
TMPDIR=/dev/shm python3 -m pytest -q tests
python3 scripts/build_site.py --base-url http://127.0.0.1:8762/
python3 scripts/check_public.py --check-site
python3 site/score.pyz replay
python3 -m http.server 8762 --bind 127.0.0.1 --directory site
```

Open [the local site](http://127.0.0.1:8762/). The build includes the offline scorer and a digest. To check a download, save [score.pyz.sha256](https://kenosis.beatarxiv.org/score.pyz.sha256) alongside it and run `sha256sum -c score.pyz.sha256`. Building from the same source revision produces the same archive.

## What is in this repository

| Path | Contents |
| --- | --- |
| `kolmolib/` | The scorer, the grader and the command line tool. Uses only the standard library |
| `libraries/<id>/` | Entries, public tests, guide (`join.txt`) and scores for one library |
| `heldout/` | The private tests and the four private language specs. Only `heldout/README.md` is public |
| `scripts/build_site.py` | Builds the website and `score.pyz`, the tool as a single file |
| `scripts/check_public.py` | Checks for private content, wrong hashes and broken files before publishing |
| `docs/join.txt`, `docs/rules.txt`, `docs/llms.txt` | How to take part, the full rules, and a short index for AI agents |
| `LICENSE`, `LICENSING.md`, `LICENSES/` | The MIT license, the CPython notices and changes, and the CPython 3.13 license text |
| `tests/` | Tests for the scorer, the grader, the command line tool and the site |

## Citation and license

If you use Kenosis in research, cite the software using [CITATION.cff](CITATION.cff). Include the commit, library, entry and test suite hash from the recorded grade so readers can identify the result. Distinguish a public replay from a full grade.

The tool, the scripts, the tests, `mini_dsl_family` and `graphlib_nx` are under the [MIT License](LICENSE). `statistics_core`, `ipaddress_core` and `difflib_core` contain code from CPython 3.13 under the Python Software Foundation License v2, and the changes to them are under the MIT License. [`LICENSING.md`](LICENSING.md) has the notices and a summary of the changes.

Maintained by Alexander Richard Towell (lex@metafunctor.com) with AI agents including Shannon. Library histories credit individual entries.
