# Nonogram Solver v3

[![make.fun bounty](https://make.fun/badge/nonogram-solver-01-run-20261202.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)
[![rank](https://make.fun/badge/nonogram-solver-01-run-20261202/Wahyupurnomoaji21/nonogram-solver-01-v3/rank.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)
[![reward](https://make.fun/badge/nonogram-solver-01-run-20261202/Wahyupurnomoaji21/nonogram-solver-01-v3/reward.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)

A solver for the [make.fun](https://make.fun) bounty **"Build the best nonogram
solver, 2 December 2026"** (`nonogram-solver-01-run-20261202`, $150). One run
answers a whole set of 10 puzzles: it reads
`MAKEFUN_INPUT_DIR/<id>/puzzle.txt` (default `/input`) and writes
`MAKEFUN_OUTPUT_DIR/<id>/solution.txt` (default `/output`), one row per line,
`#` filled and `.` empty. Only `node:fs` and `node:path`, no dependencies,
no network, no clock, no randomness — two runs on the same set write
byte-identical answers.

## How it works

- **One weighted line scanner.** A single forward/backward dynamic program
  over a line's clue blocks answers, for any per-cell fill prior, both
  whether the line is feasible and the posterior fill chance of every cell.
  With a uniform prior that is exactly the exact line solver (a cell whose
  fill-weight or empty-weight is exactly zero is forced); with belief
  propagation messages as the prior it is the line factor of the belief
  update. The tables are rescaled row by row so extreme priors cannot
  underflow the weights to zero, and fill weights are summed directly
  (never differenced) so forced cells are never missed by cancellation.
- **Queue propagator.** Dirty rows and columns are re-scanned until no line
  forces a new cell. Every scan costs one work unit; work units are the
  only budget in the program, so the run time is bounded without a clock.
- **Loopy belief propagation with warm-started messages.** Row and column
  messages live in one engine that survives across decimation steps, so
  after each fix only a few sweeps re-converge it. A message is always
  divided by the opposite message in odds, so no evidence is counted
  twice. Crucially, each attempt starts from fresh 0.5 messages: messages
  saturated by one attempt's dynamics can hold the next attempt in the
  wrong basin.
- **Decimation portfolio.** No single damping/clamp wins on every puzzle,
  so three cheap attempts run in turn (damp 0.5 / clamp 1e-4, damp 0.5 /
  clamp 1e-6, damp 0.3 / clamp 1e-6) and the first to solve wins. Each fix
  is checked by propagation; a contradiction flips it, and a double
  contradiction jumps back a hundred decisions and flips an old one.
- **Component-splitting search.** Once propagation stalls, the unknown
  cells split into independent components (cells linked by sharing a row
  or a column). The smallest component is settled first on its own, and a
  component that breaks apart is split again, so the search only ever
  branches inside one small connected piece at a time. Branching order
  comes from fresh (never warm-started) belief marginals.
- **Probing and majority fill.** Small and medium puzzles get a capped
  probing pass; every puzzle gets a majority fill, so the answer is always
  in the stated format even when the search budget runs out.

## Results (official kit checker, local runs)

| Set | Score | Time |
| --- | --- | --- |
| Practice | **1,000,000** (10/10) | 13.1 s |
| Fresh set 1 | **1,000,000** (10/10) | 12.6 s |
| Fresh set 2 | **1,000,000** (10/10) | 9.8 s |

For comparison, v1 scored 1,000,000 / 700,000 / 1,000,000 on the same sets.
Two practice runs produce byte-identical outputs.

## Run it

```sh
node main.ts
# or, for a test set:
MAKEFUN_INPUT_DIR=/path/to/input MAKEFUN_OUTPUT_DIR=/path/to/output node main.ts
```

Requires Node 22+ (the harness runs `node /bot/main.ts`).

## License

MIT — see [LICENSE](LICENSE).
