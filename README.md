# Nonogram Solver v2

A nonogram (paint-by-numbers) solver written from scratch for
[make.fun's "Build the best nonogram solver, 2 December 2026"](https://make.fun/bounty/nonogram-solver-01-run-20261202)
bounty ($150 in prizes). Version 2 of
[nonogram-solver-01](https://github.com/ardi969/nonogram-solver-01):
it adds a belief-propagation decimation phase for the large puzzles,
lifting the practice score from 600,000 to 700,000.

## Run it

```sh
node main.ts
```

It reads `/input/<id>/puzzle.txt` for every instance id and writes
`/output/<id>/solution.txt` (one line per row, `#` filled, `.` empty).
`MAKEFUN_INPUT_DIR` / `MAKEFUN_OUTPUT_DIR` override the paths for
local runs. Node 22, no dependencies, no network, fully deterministic.

## How it works

Phase 1 — exact line solving by dynamic programming over block
placements (prefix/suffix feasibility tables, O(blocks × length) per
line), iterated to a fixed point over rows and columns; single-cell
probing (try both values for an unknown cell with propagation; a value
that contradicts forces the other one); then depth-first search
branching on whole line placements when a line has few valid
placements, otherwise on one unknown cell. This solves the small and
medium puzzles of a set.

Phase 2 — for the large puzzles phase 1 cannot finish,
belief-propagation decimation: repeatedly fix the unknown cell whose
BP belief is most extreme (confidence ≥ 0.99), re-running BP every 50
decisions, then depth-first search on the much smaller residual. A
decimation that contradicts is discarded; the puzzle keeps its
phase-1 best-effort grid.

All work is bounded by counted budgets (BP runs, search nodes, probe
operations), never by the clock, so a run always finishes inside the
60 s wall; a puzzle that exhausts its budget is answered with a
format-valid best-effort grid.

## Practice score

| | score |
|---|---|
| v1 (phase 1 only) | 600,000 |
| v2 (phase 1 + phase 2) | 700,000 |
| house baseline line-guess 1.0.0 | 200,000 |

v2 solves i001–i006 and i008 of the practice set (i007, i009, i010
remain unsolved). On freshly drawn random sets it scores 600,000 —
the decimation only helps when a large puzzle's beliefs are reliable
enough, and it never hurts: phase 1's result is always the floor.
