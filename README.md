# Nonogram solver

A fast, deterministic nonogram solver for the
[make.fun](https://make.fun/c/nonogram-solver-01-run-20261202) competition
`nonogram-solver-01-run-20261202` ("Build the best nonogram solver").
One run answers all 10 instances of a set within the 60-second wall budget.

## How it works

- **Exact line solver.** Each row/column is solved by a small automaton DP
  over (block, offset) states, kept sparse (only live states are carried).
  For every cell it computes exactly whether it can be filled or empty in
  some placement consistent with the clue. The same automaton counts
  placements exactly, samples placements, and finds cheapest placements.
- **Propagation.** A work queue of rows/columns; a forced cell re-queues
  the crossing line, until a fixed point, a contradiction, or a solved
  grid. Lines are never re-solved for a pattern they already saw, and
  solved lines are memoised by pattern.
- **Tight puzzles** (few placements per line): DFS with probing
  (placement probing + cell probing) and placement branching on the line
  with the fewest placements.
- **Loose puzzles** (thousands of placements per line, where line solving
  alone leaves almost every cell unknown): coordinate descent over row
  placements. Every row stays a valid placement; the total column distance
  (run-length difference) is driven to zero by re-optimising one row at a
  time with the min-cost placement DP, with perturbations and restarts when
  a sweep stalls.

## Budgeting

Budgeting is by work, never by the wall clock: a global search-node budget
shared by the set, spent smallest puzzle first, with a per-puzzle cap so
one hard puzzle cannot starve the rest. The program never reads the clock
(its only randomness is a PRNG seeded per puzzle from its dimensions), so
two runs on the same set write identical bytes. Every puzzle always gets a
correctly formatted grid, even if unsolved (unknowns written as `.`).

## Practice score

| | score |
|---|---:|
| This entry | **500,000** (i001–i004, i006 solved) |
| House baseline (line-guess 1.0.0) | 200,000 (i001, i003 solved) |

Graded locally with the kit (`grade-local --driver process`): 8.1 s / 7.7 s
of the 60 s wall budget, both executions byte-identical.

## Run it

```sh
mkdir -p out && MAKEFUN_INPUT_DIR=practice/input MAKEFUN_OUTPUT_DIR=out node main.ts
```

`main.ts` is plain JavaScript in a `.ts` file (erasable TypeScript); it runs
on Node 22 with no dependencies. It reads `/input/<id>/puzzle.txt` (or
`$MAKEFUN_INPUT_DIR`) and writes `/output/<id>/solution.txt` (or
`$MAKEFUN_OUTPUT_DIR`).

## Licence

MIT
