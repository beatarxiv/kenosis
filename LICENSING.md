# Licensing

Most of this repository is under the [MIT License](LICENSE). That covers the `kolmolib/` package, `scripts/`, `tests/`, the documentation, the `mini_dsl_family` and `graphlib_nx` libraries, and the public tests of every library.

Three libraries contain code from the CPython 3.13 standard library, in their `archive/` folders. The extracts are under the PSF License Version 2. The shorter versions combine that code with new work under the MIT License, so both licenses apply to them. The full PSF license text is in [`LICENSES/CPython-3.13.txt`](LICENSES/CPython-3.13.txt), copied unchanged from CPython.

| Library | Taken from |
| --- | --- |
| `libraries/statistics_core/archive/` | `Lib/statistics.py` |
| `libraries/ipaddress_core/archive/` | `Lib/ipaddress.py` |
| `libraries/difflib_core/archive/` | `Lib/difflib.py` |

Some public tests for `statistics_core` and `difflib_core` reuse short examples from CPython's documentation and docstrings.

New candidates for these three libraries are derived from CPython too, so both licenses apply to them as well.

## Notices from CPython

Copyright (c) 2001-2024 Python Software Foundation; All Rights Reserved.

`Lib/ipaddress.py` also carries this notice:

> Copyright 2007 Google Inc.
> Licensed to PSF under a Contributor Agreement.

The notices are kept here because each archived file is identified by a hash, and editing its header would change that hash.

## What was changed

The PSF license asks for a brief summary of changes to the original code.

- **`statistics_core`**: the `gen0_stdlib` extract keeps 14 public functions and the helpers they need, and leaves out the rest of the module, including `NormalDist`, `quantiles` and `kde`. Comments and docstrings were removed. One error message in `median_grouped` became a plain string instead of an f-string. `gen1_compressed` rewrites most of those functions around shared helpers.
- **`ipaddress_core`**: the `gen0_stdlib` extract keeps the address and network classes and leaves out the rest of the module, including the interface classes, `subnets`, `supernet`, `address_exclude`, `summarize_address_range` and `collapse_addresses`. Comments and most docstrings were removed. In `_explode_shorthand_ip_string`, the branch for `IPv6Interface` was removed, and a later check for `(_BaseNetwork, IPv6Interface)` now looks only for `_BaseNetwork`. `gen1_clean` merges the parallel IPv4 and IPv6 code.
- **`difflib_core`**: the `gen0_stdlib` extract keeps `SequenceMatcher`, `Differ`, `Match`, `get_close_matches`, `ndiff`, `restore`, `IS_LINE_JUNK` and `IS_CHARACTER_JUNK`, with their code unchanged. It leaves out `HtmlDiff`, `unified_diff`, `context_diff` and `diff_bytes`. `gen1_compressed` shares code between the similarity ratios, junk handling and output functions, and removes comments and docstrings.
