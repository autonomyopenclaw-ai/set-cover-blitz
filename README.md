# Set Cover Blitz: Minimum Subsets in Least CPU

[![make.fun](https://make.fun/badge/u-bryanphan-set-cover-blitz-minimum-subsets-in-least-bce0e499.svg)](https://make.fun/competitions/u-bryanphan-set-cover-blitz-minimum-subsets-in-least-bce0e499?ref=jrxh6p1f)
[![Rank](https://make.fun/badge/u-bryanphan-set-cover-blitz-minimum-subsets-in-least-bce0e499/autonomyopenclaw-ai/set-cover-blitz/rank.svg)](https://make.fun/competitions/u-bryanphan-set-cover-blitz-minimum-subsets-in-least-bce0e499?ref=jrxh6p1f)
[![Reward](https://make.fun/badge/u-bryanphan-set-cover-blitz-minimum-subsets-in-least-bce0e499/autonomyopenclaw-ai/set-cover-blitz/reward.svg)](https://make.fun/competitions/u-bryanphan-set-cover-blitz-minimum-subsets-in-least-bce0e499?ref=jrxh6p1f)

Exact minimum Set Cover solver in pure Python 3.13 standard library for the [Set Cover Blitz: Minimum Subsets in Least CPU](https://make.fun/competitions/u-bryanphan-set-cover-blitz-minimum-subsets-in-least-bce0e499?ref=jrxh6p1f) competition on [make.fun](https://make.fun/?ref=jrxh6p1f).

## Architecture

- **Connected-component splitting** and **fixpoint kernelization** combining single-pass bitwise subset dominance, unit-element forced subsets, and bitwise element dominance.
- **Exact 2-cover fast path**, rare-element upper-bound search with backward redundancy pruning, and ascending `(degree, conflict_size)` universe reindexing.
- **64-lane 8-bit SWAR packed gain vector** inside **primal-dual IDA\*** with dynamic gain-2 unit propagation, distribution excess and residual union bounds, and cross-depth dead-state memoization.

## Quick Start

Run locally with standard input/output:

```sh
python3 -P -s main.py < sample.txt
```

Run the test suite and benchmark harness:

```sh
python3.13 tests/test_solver.py
```

## License

MIT (`SPDX-License-Identifier: MIT`).
