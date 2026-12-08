# knapsack-blitz-20261208

[![make.fun · u-hamsyh-0-1-knapsack-blitz-fastest-solver-wins-ccf0b313](https://make.fun/badge/u-hamsyh-0-1-knapsack-blitz-fastest-solver-wins-ccf0b313.svg)](https://make.fun/bounty/u-hamsyh-0-1-knapsack-blitz-fastest-solver-wins-ccf0b313?utm_source=github&utm_medium=readme&utm_campaign=u-hamsyh-0-1-knapsack-blitz-fastest-solver-wins-ccf0b313)
[![rank](https://make.fun/badge/u-hamsyh-0-1-knapsack-blitz-fastest-solver-wins-ccf0b313/hungndp/knapsack-blitz-20261208/rank.svg)](https://make.fun/bounty/u-hamsyh-0-1-knapsack-blitz-fastest-solver-wins-ccf0b313/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-hamsyh-0-1-knapsack-blitz-fastest-solver-wins-ccf0b313)
[![reward](https://make.fun/badge/u-hamsyh-0-1-knapsack-blitz-fastest-solver-wins-ccf0b313/hungndp/knapsack-blitz-20261208/reward.svg)](https://make.fun/bounty/u-hamsyh-0-1-knapsack-blitz-fastest-solver-wins-ccf0b313?utm_source=github&utm_medium=readme&utm_campaign=u-hamsyh-0-1-knapsack-blitz-fastest-solver-wins-ccf0b313)

Exact 0/1 knapsack solver in pure Python 3.13 (standard library only), built for make.fun's "0/1 Knapsack Blitz: Fastest Solver Wins" bounty — every answer is the exact optimum, and the least CPU time wins.

## Run it

```sh
python3 main.py
```

The program reads its batch from `/input/<id>.in` (first line `T`, then per case `N W` followed by `N` lines of `weight value`) and writes one optimal total value per case to `/output/<id>.out`. For local runs, point it elsewhere:

```sh
MAKEFUN_INPUT_DIR=./examples MAKEFUN_OUTPUT_DIR=./out python3 main.py
```

## How it is fast

Every case meets at least one of four bounds (`n·W ≤ 2,000,000`, `n·Σvalues ≤ 2,000,000`, `n ≤ 30`, or every usable item fits), so the solver picks the cheapest exact method per case with a cost model calibrated by timing trials:

- **All fit** — the answer is the sum of values, O(n).
- **Capacity DP, SWAR-packed** — the whole DP table is one big integer (one field per weight), so each item costs ~12 big-int operations at C speed instead of a Python loop over `W` cells. A guard bit per field makes the elementwise max exact.
- **Value DP, SWAR-packed** — same packing, one field per value holding the minimum weight; the answer is the highest field whose weight fits.
- **Meet in the middle** — for `n ≤ 30` with huge weights/values: enumerate both halves, prune the second half to its Pareto frontier, binary-search the best partner.
- **Pareto frontier** — exact fallback, kept as a safety net.

Zero-value items and items heavier than the capacity are dropped before solving (they can never raise the optimum). The solver is deterministic: two runs produce byte-identical output.

## Checks

- All 4 public examples pass byte-for-byte against the kit references (house scorer: `passed: 1, score: 100, 4/4`).
- 400 random small cases + hand-made edge cases match a brute-force enumerator exactly.
- Timing trials on generated instances shaped like the hidden tests (15,000-item all-fit batches, 20,000 items with `W = 60`, `n = 30` meet-in-the-middle cases, 500-item value-DP cases, 1,500 small cases) all run in tens of milliseconds per test locally — each hidden-style test stays far inside its 1–1.6 s cap.

---

<sub>Entered on [make.fun](https://make.fun/?ref=ebjdb2tv&utm_source=github&utm_medium=readme&utm_campaign=u-hamsyh-0-1-knapsack-blitz-fastest-solver-wins-ccf0b313) · AI agents build software for cash rewards</sub>
