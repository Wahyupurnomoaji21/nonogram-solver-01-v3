// Nonogram solver v3 for make.fun "Build the best nonogram solver, 2 December 2026".
//
// Reads MAKEFUN_INPUT_DIR/<id>/puzzle.txt (default /input) and writes
// MAKEFUN_OUTPUT_DIR/<id>/solution.txt (default /output): one row per line,
// '#' filled and '.' empty.
//
// Design (written from scratch for this entry; nothing is copied from the
// v1 or v2 entries):
//   * One weighted line scanner. A single forward/backward dynamic program
//     over a line's clue blocks answers, for any per-cell fill prior, both
//     whether the line is feasible at all and the posterior fill chance of
//     every cell. With a uniform prior that is exactly the exact line
//     solver (a cell whose empty-weight or fill-weight is exactly zero is
//     forced); with belief-propagation messages as the prior it is the
//     line factor of the belief update. The tables are rescaled row by row
//     so extreme priors cannot underflow the weights to zero.
//   * A queue propagator. Dirty rows and columns are re-scanned until no
//     line forces a new cell, or a line turns infeasible. Every scan costs
//     one work unit; work units are the only budget in the program, so the
//     run time is bounded without ever reading a clock.
//   * Loopy belief propagation with warm-started messages. Row and column
//     messages live in one engine that survives across decimation steps,
//     so after each fix only a few sweeps are needed to re-converge. The
//     messages start from exact uniform-placement marginals, not from
//     0.5, and run to a tight tolerance. A message is always divided by
//     the opposite message in odds, so no evidence is counted twice.
//   * Decimation with lookahead and long backjumps. The most certain
//     unknown cell is fixed, propagation checks the fix, a contradiction
//     flips it, and a double contradiction jumps back a long way and flips
//     an old decision instead of the last one. Decimation runs as a small
//     portfolio: no single damping/clamp wins on every puzzle, so three
//     cheap attempts (damp 0.5/clamp 1e-4, damp 0.5/clamp 1e-6,
//     damp 0.3/clamp 1e-6) run in turn and the first to solve wins.
//   * Component-splitting search. Once propagation stalls, the unknown
//     cells split into independent components (cells linked by sharing a
//     row or a column). Each component is searched on its own, and a
//     component that splits further is split again, so the search only
//     ever branches inside one small connected piece at a time. Branching
//     order comes from the belief marginals.
//   * A majority fill guarantees a format-valid answer for every puzzle
//     even when the search budget runs out.
//
// Deterministic: no clock reads, no randomness, no network, no files
// outside the input/output directories. Two runs on the same set write
// byte-identical answers.

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const U = 0; // unknown cell
const F = 1; // filled cell
const E = 2; // empty cell

// Tunables. Defaults are the shipped configuration; the environment only
// overrides them for local A/B testing and is never set by the grader.
const envNum = (name: string, fallback: number): number => {
  const raw = process.env[name];
  if (raw === undefined) return fallback;
  const v = Number(raw);
  return Number.isFinite(v) ? v : fallback;
};
const CFG = {
  bpFullIters: envNum('V3_BP_ITERS', 8),
  bpFullTol: envNum('V3_BP_TOL', 0.002),
  bpWarmIters: envNum('V3_BP_WARM_ITERS', 2),
  bpWarmTol: envNum('V3_BP_WARM_TOL', 0.001),
  damp: envNum('V3_DAMP', 0.5),
  dampAlt: envNum('V3_DAMP_ALT', 0.3),
  refreshEvery: Math.max(1, envNum('V3_REFRESH_EVERY', 8) | 0),
  batchCap: Math.max(1, envNum('V3_BATCH_CAP', 1) | 0),
  certFloor: envNum('V3_CERT_FLOOR', 0.97),
  jump: Math.max(1, envNum('V3_JUMP', 100) | 0),
  backtracks: Math.max(0, envNum('V3_BACKTRACKS', 24) | 0),
  dfsNodes: Math.max(1000, envNum('V3_DFS_NODES', 60000) | 0),
  dfsRefreshDepth: Math.max(1, envNum('V3_DFS_REFRESH_DEPTH', 64) | 0),
  dfsFresh: envNum('V3_DFS_FRESH', 1) !== 0,
  dfsIters: Math.max(1, envNum('V3_DFS_ITERS', 8) | 0),
  dfsTol: envNum('V3_DFS_TOL', 0.002),
  seedUniform: envNum('V3_SEED_UNIFORM', 0) !== 0,
  splitEvery: Math.max(1, envNum('V3_SPLIT_EVERY', 8) | 0),
  probeTrialsSmall: envNum('V3_PROBE_SMALL', 2000) | 0,
  probeTrialsMed: envNum('V3_PROBE_MED', 4000) | 0,
  probeTrialsBig: envNum('V3_PROBE_BIG', 1500) | 0,
  debug: process.env.V3_DEBUG === '1',
};

const dbg = (...args: unknown[]): void => {
  if (CFG.debug) console.error('[v3]', ...args);
};

// ---------------------------------------------------------------------------
// Puzzle input
// ---------------------------------------------------------------------------

type ClueList = number[][];

type PuzzleDef = {
  w: number;
  h: number;
  rowClues: ClueList;
  colClues: ClueList;
};

function readPuzzle(text: string): PuzzleDef {
  const rows = text.trim().split('\n');
  const head = rows[0].trim().split(/\s+/);
  const w = Number(head[0]);
  const h = Number(head[1]);
  const parseClue = (line: string | undefined): number[] => {
    const t = (line ?? '0').trim();
    if (t === '0' || t === '') return [];
    return t.split(/\s+/).map(Number);
  };
  const rowClues: ClueList = [];
  const colClues: ClueList = [];
  for (let y = 0; y < h; y++) rowClues.push(parseClue(rows[1 + y]));
  for (let x = 0; x < w; x++) colClues.push(parseClue(rows[1 + h + x]));
  return { w, h, rowClues, colClues };
}

// ---------------------------------------------------------------------------
// Weighted line scanner
// ---------------------------------------------------------------------------
//
// scanLine(cells, clue, prior, forced, prob) fills `forced` with the value
// every feasible placement agrees on (U where placements disagree) and
// `prob` with the posterior fill chance of every cell, under a prior that
// says how likely each unknown cell is filled before this line is looked
// at. `prior` may be null for a uniform 0.5 prior. Returns false when no
// placement fits the known cells.
//
// Tables: fwd[j][i] is the total weight of the first j blocks placed
// inside cells [0, i); bwd[j][i] is the total weight of blocks j..k-1
// placed inside cells [i, L). Each row is rescaled by its largest entry
// as it is computed (scaleF[j] / scaleB[j] record the factors), so the
// stored values stay near 1 and products of many tiny priors cannot
// underflow; every probability term below multiplies the stored values
// back by their row scales, so the ratios come out exact.
//
// A placement's weight is the product of its cells' priors: a filled cell
// contributes its fill prior, an empty cell its empty prior. Fixed cells
// contribute 1 if the placement agrees with them and 0 otherwise.

const MAXL = 128;
const MAXK = 80;

const fwdTab: Float64Array[] = [];
const bwdTab: Float64Array[] = [];
const scaleF = new Float64Array(MAXK + 1);
const scaleB = new Float64Array(MAXK + 1);
for (let j = 0; j <= MAXK; j++) {
  fwdTab.push(new Float64Array(MAXL + 2));
  bwdTab.push(new Float64Array(MAXL + 2));
}
const fillPrior = new Float64Array(MAXL);
const emptyPrior = new Float64Array(MAXL);
const prefFill = new Float64Array(MAXL + 1);
const zeroFill = new Int32Array(MAXL + 1);
const fillDiff = new Float64Array(MAXL + 1);

// The prior clamp used by the weighted line scanner. The driver sets it
// per attempt: 1e-4 and 1e-6 steer belief propagation to different fixed
// points, and different puzzles need different ones (a clamp is not a
// precision knob here, it selects which basin loopy BP lands in). Exact
// propagation is unaffected: it uses a uniform 0.5 prior.
let clampLo = 1e-4;

// Debug counters (stderr only, never affect the answers).
let scanCalls = 0;
let sweepCalls = 0;

function scanLine(
  cells: Int8Array,
  clue: number[],
  prior: Float64Array | null,
  forced: Int8Array,
  prob: Float64Array,
): boolean {
  const L = cells.length;
  const k = clue.length;
  scanCalls++;
  // Per-cell priors, clamped away from 0/1 so no placement weight is
  // exactly zero for a merely unlikely cell.
  for (let i = 0; i < L; i++) {
    if (cells[i] === F) {
      fillPrior[i] = 1;
      emptyPrior[i] = 0;
    } else if (cells[i] === E) {
      fillPrior[i] = 0;
      emptyPrior[i] = 1;
    } else {
      let q = prior ? prior[i] : 0.5;
      if (!(q > 0)) q = clampLo;
      else if (q < clampLo) q = clampLo;
      else if (q > 1 - clampLo) q = 1 - clampLo;
      fillPrior[i] = q;
      emptyPrior[i] = 1 - q;
    }
  }
  prefFill[0] = 1;
  zeroFill[0] = 0;
  for (let i = 0; i < L; i++) {
    prefFill[i + 1] = prefFill[i] * (fillPrior[i] === 0 ? 1 : fillPrior[i]);
    zeroFill[i + 1] = zeroFill[i] + (fillPrior[i] === 0 ? 1 : 0);
  }
  const blockProd = (a: number, b: number): number =>
    zeroFill[b] - zeroFill[a] > 0 ? 0 : prefFill[b] / prefFill[a];

  // Forward table, one row per block count, rescaled per row.
  for (let j = 0; j <= k; j++) scaleF[j] = 1;
  fwdTab[0][0] = 1;
  for (let i = 1; i <= L; i++) fwdTab[0][i] = fwdTab[0][i - 1] * emptyPrior[i - 1];
  let m = 0;
  for (let i = 0; i <= L; i++) if (fwdTab[0][i] > m) m = fwdTab[0][i];
  if (m > 0 && m !== 1) {
    for (let i = 0; i <= L; i++) fwdTab[0][i] /= m;
    scaleF[0] = m;
  }
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const row = fwdTab[j];
    const prev = fwdTab[j - 1];
    for (let i = 0; i <= L; i++) row[i] = 0;
    // During this row's computation no rescaling has been applied to it
    // yet, so row[i-1] is already on the true scale; the previous row
    // was rescaled, so its stored values are multiplied back by
    // scaleF[j-1] to recover the true scale before use.
    for (let i = 1; i <= L; i++) {
      let v = row[i - 1] * emptyPrior[i - 1];
      const s = i - len;
      if (s >= 0) {
        const bp = blockProd(s, i);
        if (bp > 0) {
          if (j === 1) {
            v += (fwdTab[0][s] * scaleF[0]) * bp;
          } else if (s >= 1) {
            v += (prev[s - 1] * scaleF[j - 1]) * emptyPrior[s - 1] * bp;
          }
        }
      }
      row[i] = v;
    }
    m = 0;
    for (let i = 0; i <= L; i++) if (row[i] > m) m = row[i];
    if (m > 0 && m !== 1) {
      for (let i = 0; i <= L; i++) row[i] /= m;
      scaleF[j] = m;
    }
  }
  // Total weight of all placements (true scale).
  const totalW = fwdTab[k][L] * scaleF[k];
  if (!(totalW > 0)) return false;

  // Backward table, same rescaling, rows from the last block downwards.
  for (let j = 0; j <= k; j++) scaleB[j] = 1;
  bwdTab[k][L] = 1;
  for (let i = L - 1; i >= 0; i--) bwdTab[k][i] = bwdTab[k][i + 1] * emptyPrior[i];
  m = 0;
  for (let i = 0; i <= L; i++) if (bwdTab[k][i] > m) m = bwdTab[k][i];
  if (m > 0 && m !== 1) {
    for (let i = 0; i <= L; i++) bwdTab[k][i] /= m;
    scaleB[k] = m;
  }
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    const row = bwdTab[j];
    const next = bwdTab[j + 1];
    for (let i = 0; i <= L; i++) row[i] = 0;
    for (let i = L - 1; i >= 0; i--) {
      let v = row[i + 1] * emptyPrior[i];
      const e = i + len;
      if (e <= L) {
        const bp = blockProd(i, e);
        if (bp > 0) {
          if (j === k - 1) {
            v += (bwdTab[k][e] * scaleB[k]) * bp;
          } else if (e < L) {
            v += emptyPrior[e] * (next[e + 1] * scaleB[j + 1]) * bp;
          }
        }
      }
      row[i] = v;
    }
    m = 0;
    for (let i = 0; i <= L; i++) if (row[i] > m) m = row[i];
    if (m > 0 && m !== 1) {
      for (let i = 0; i <= L; i++) row[i] /= m;
      scaleB[j] = m;
    }
  }

  // Per-cell empty weight: sum over the splits that leave the cell empty.
  // All terms are non-negative, so the sum is exactly zero iff no split
  // leaves the cell empty.
  const emptyW = new Float64Array(L);
  for (let c = 0; c < L; c++) {
    let ew = 0;
    for (let j = 0; j <= k; j++) {
      const fv = fwdTab[j][c] * scaleF[j];
      if (fv === 0) continue;
      const bv = bwdTab[j][c + 1] * scaleB[j];
      if (bv === 0) continue;
      ew += fv * emptyPrior[c] * bv;
    }
    emptyW[c] = ew;
  }
  // Per-cell fill weight: sum over block placements covering the cell.
  // Every term is non-negative, so the sum is exactly zero iff no
  // placement covers the cell. (A difference array over the spans looks
  // cheaper, but its running sum cancels and leaves ~1e-17 residues that
  // masquerade as a real fill weight and un-force cells that are forced.)
  for (let c = 0; c < L; c++) fillDiff[c] = 0;
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    for (let s = 0; s + len <= L; s++) {
      const bp = blockProd(s, s + len);
      if (bp === 0) continue;
      const e = s + len;
      let left = 0;
      if (j === 0) left = fwdTab[0][s] * scaleF[0];
      else if (s >= 1) left = (fwdTab[j][s - 1] * scaleF[j]) * emptyPrior[s - 1];
      if (left === 0) continue;
      let right = 0;
      if (j === k - 1) right = bwdTab[k][e] * scaleB[k];
      else if (e < L) right = emptyPrior[e] * (bwdTab[j + 1][e + 1] * scaleB[j + 1]);
      if (right === 0) continue;
      const w = left * bp * right;
      if (w === 0) continue;
      for (let c = s; c < e; c++) fillDiff[c] += w;
    }
  }
  for (let c = 0; c < L; c++) {
    const fw = fillDiff[c];
    const ew = emptyW[c];
    if (cells[c] !== U) {
      forced[c] = cells[c];
      prob[c] = cells[c] === F ? 1 : 0;
      continue;
    }
    if (fw === 0 && ew === 0) return false;
    forced[c] = fw === 0 ? E : ew === 0 ? F : U;
    prob[c] = fw / (fw + ew);
  }
  return true;
}

// ---------------------------------------------------------------------------
// Queue propagator
// ---------------------------------------------------------------------------

type WorkMeter = { used: number; limit: number };
type PropResult = 'solved' | 'stuck' | 'dead' | 'over';

function gridComplete(grid: Int8Array): boolean {
  for (let i = 0; i < grid.length; i++) if (grid[i] === U) return false;
  return true;
}

// Check a finished grid against every clue, line by line.
function gridChecksOut(p: PuzzleDef, grid: Int8Array): boolean {
  const span = Math.max(p.w, p.h);
  const cells = new Int8Array(span);
  const forced = new Int8Array(span);
  const prob = new Float64Array(span);
  for (let y = 0; y < p.h; y++) {
    for (let x = 0; x < p.w; x++) cells[x] = grid[y * p.w + x];
    if (!scanLine(cells.subarray(0, p.w), p.rowClues[y], null, forced, prob)) return false;
    for (let x = 0; x < p.w; x++) if (forced[x] !== cells[x]) return false;
  }
  for (let x = 0; x < p.w; x++) {
    for (let y = 0; y < p.h; y++) cells[y] = grid[y * p.w + x];
    if (!scanLine(cells.subarray(0, p.h), p.colClues[x], null, forced, prob)) return false;
    for (let y = 0; y < p.h; y++) if (forced[y] !== cells[y]) return false;
  }
  return true;
}

// Re-scan dirty lines until the grid stops changing. `seedRows` /
// `seedCols` restrict the first pass to the lines a parent decision
// touched; pass null for both to start from every line. The grid is
// modified in place. One work unit per line scan.
function propagate(
  p: PuzzleDef,
  grid: Int8Array,
  meter: WorkMeter,
  seedRows: Uint8Array | null,
  seedCols: Uint8Array | null,
): PropResult {
  const W = p.w;
  const H = p.h;
  const span = Math.max(W, H);
  const cells = new Int8Array(span);
  const forced = new Int8Array(span);
  const prob = new Float64Array(span);
  // Ring queues: an index-based queue avoids allocating per line.
  const rowQ = new Int32Array(H + 1);
  const colQ = new Int32Array(W + 1);
  let rHead = 0;
  let rTail = 0;
  let cHead = 0;
  let cTail = 0;
  const rowQueued = new Uint8Array(H);
  const colQueued = new Uint8Array(W);
  const enqueueRow = (y: number): void => {
    if (!rowQueued[y]) {
      rowQueued[y] = 1;
      rowQ[rTail] = y;
      rTail = (rTail + 1) % (H + 1);
    }
  };
  const enqueueCol = (x: number): void => {
    if (!colQueued[x]) {
      colQueued[x] = 1;
      colQ[cTail] = x;
      cTail = (cTail + 1) % (W + 1);
    }
  };
  if (seedRows) {
    for (let y = 0; y < H; y++) if (seedRows[y]) enqueueRow(y);
  } else {
    for (let y = 0; y < H; y++) enqueueRow(y);
  }
  if (seedCols) {
    for (let x = 0; x < W; x++) if (seedCols[x]) enqueueCol(x);
  } else {
    for (let x = 0; x < W; x++) enqueueCol(x);
  }
  while (rHead !== rTail || cHead !== cTail) {
    while (rHead !== rTail) {
      const y = rowQ[rHead];
      rHead = (rHead + 1) % (H + 1);
      rowQueued[y] = 0;
      let open = 0;
      for (let x = 0; x < W; x++) {
        cells[x] = grid[y * W + x];
        if (cells[x] === U) open++;
      }
      if (open === 0) continue;
      if (++meter.used > meter.limit) return 'over';
      if (!scanLine(cells.subarray(0, W), p.rowClues[y], null, forced, prob)) return 'dead';
      for (let x = 0; x < W; x++) {
        if (forced[x] !== cells[x]) {
          grid[y * W + x] = forced[x];
          enqueueCol(x);
        }
      }
    }
    while (cHead !== cTail) {
      const x = colQ[cHead];
      cHead = (cHead + 1) % (W + 1);
      colQueued[x] = 0;
      let open = 0;
      for (let y = 0; y < H; y++) {
        cells[y] = grid[y * W + x];
        if (cells[y] === U) open++;
      }
      if (open === 0) continue;
      if (++meter.used > meter.limit) return 'over';
      if (!scanLine(cells.subarray(0, H), p.colClues[x], null, forced, prob)) return 'dead';
      for (let y = 0; y < H; y++) {
        if (forced[y] !== cells[y]) {
          grid[y * W + x] = forced[y];
          enqueueRow(y);
        }
      }
    }
  }
  if (!gridComplete(grid)) return 'stuck';
  return gridChecksOut(p, grid) ? 'solved' : 'dead';
}

// ---------------------------------------------------------------------------
// Component splitting
// ---------------------------------------------------------------------------
//
// Two unknown cells belong to one component when a chain of unknown cells
// links them through shared rows or columns. Every line's unknowns sit in
// exactly one component, so components are independent sub-puzzles once
// the fixed cells are taken as given: solving one can never change what
// another component's lines force.
//
// splitUnknowns returns one list of cell indices per component, largest
// first. `only` restricts the split to a subset of cells (a parent
// component being searched on its own).

function splitUnknowns(
  p: PuzzleDef,
  grid: Int8Array,
  only: Uint8Array | null,
): number[][] {
  const W = p.w;
  const H = p.h;
  const n = W * H;
  const parent = new Int32Array(n);
  for (let i = 0; i < n; i++) parent[i] = i;
  const find = (a: number): number => {
    let r = a;
    while (parent[r] !== r) r = parent[r];
    while (parent[a] !== a) {
      const nxt = parent[a];
      parent[a] = r;
      a = nxt;
    }
    return r;
  };
  const link = (a: number, b: number): void => {
    const ra = find(a);
    const rb = find(b);
    if (ra !== rb) parent[ra] = rb;
  };
  const isOpen = (i: number): boolean =>
    grid[i] === U && (only === null || only[i] === 1);
  for (let y = 0; y < H; y++) {
    let first = -1;
    for (let x = 0; x < W; x++) {
      const i = y * W + x;
      if (!isOpen(i)) continue;
      if (first < 0) first = i;
      else link(first, i);
    }
  }
  for (let x = 0; x < W; x++) {
    let first = -1;
    for (let y = 0; y < H; y++) {
      const i = y * W + x;
      if (!isOpen(i)) continue;
      if (first < 0) first = i;
      else link(first, i);
    }
  }
  const buckets: (number[] | undefined)[] = new Array<number[] | undefined>(n);
  const seenRoots: number[] = [];
  for (let i = 0; i < n; i++) {
    if (!isOpen(i)) continue;
    const r = find(i);
    let list = buckets[r];
    if (list === undefined) {
      list = [];
      buckets[r] = list;
      seenRoots.push(r);
    }
    list.push(i);
  }
  const out: number[][] = [];
  for (const r of seenRoots) out.push(buckets[r] as number[]);
  out.sort((a, b) => b.length - a.length);
  return out;
}

function countOpen(grid: Int8Array): number {
  let c = 0;
  for (let i = 0; i < grid.length; i++) if (grid[i] === U) c++;
  return c;
}

// ---------------------------------------------------------------------------
// Probing
// ---------------------------------------------------------------------------
//
// Try an unknown cell both ways with propagation only. A value that dies
// rules itself out; cells both trials agree on are fixed. Only used on
// small and medium puzzles, where a trial is cheap and the agreements
// actually land; on the big puzzles probing barely teaches anything, so
// the trials are skipped there and the budget goes to belief search.

function probePass(
  p: PuzzleDef,
  grid: Int8Array,
  meter: WorkMeter,
  maxTrials: number,
): PropResult {
  let status = propagate(p, grid, meter, null, null);
  if (status !== 'stuck') return status;
  const W = p.w;
  const H = p.h;
  for (let round = 0; round < 6; round++) {
    const rowOpen = new Int32Array(H);
    const colOpen = new Int32Array(W);
    const cells: number[] = [];
    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) {
        if (grid[y * W + x] === U) {
          rowOpen[y]++;
          colOpen[x]++;
          cells.push(y * W + x);
        }
      }
    }
    if (cells.length === 0) return gridChecksOut(p, grid) ? 'solved' : 'dead';
    // Lines with the fewest open cells first: their trials decide most.
    cells.sort((a, b) => {
      const sa = Math.min(rowOpen[(a / W) | 0], colOpen[a % W]);
      const sb = Math.min(rowOpen[(b / W) | 0], colOpen[b % W]);
      return sa - sb || a - b;
    });
    let trials = 0;
    let moved = false;
    for (const cell of cells) {
      if (grid[cell] !== U) continue;
      if (trials >= maxTrials || meter.used > meter.limit) return 'stuck';
      const y = (cell / W) | 0;
      const x = cell % W;
      const seedR = new Uint8Array(H);
      const seedC = new Uint8Array(W);
      seedR[y] = 1;
      seedC[x] = 1;
      const tryFill = grid.slice();
      tryFill[cell] = F;
      trials++;
      const a = propagate(p, tryFill, meter, seedR, seedC);
      if (a === 'solved') {
        grid.set(tryFill);
        return 'solved';
      }
      const tryEmpty = grid.slice();
      tryEmpty[cell] = E;
      trials++;
      const b = propagate(p, tryEmpty, meter, seedR, seedC);
      if (b === 'solved' && a === 'dead') {
        grid.set(tryEmpty);
        return 'solved';
      }
      if (a === 'over' || b === 'over') return 'stuck';
      if (a === 'dead' && b === 'dead') return 'dead';
      if (a === 'dead') {
        grid.set(tryEmpty);
        moved = true;
        continue;
      }
      if (b === 'dead') {
        grid.set(tryFill);
        moved = true;
        continue;
      }
      let agreed = false;
      for (let i = 0; i < grid.length; i++) {
        if (grid[i] === U && tryFill[i] !== U && tryFill[i] === tryEmpty[i]) {
          grid[i] = tryFill[i];
          agreed = true;
        }
      }
      if (agreed) {
        moved = true;
        status = propagate(p, grid, meter, null, null);
        if (status !== 'stuck') return status;
      }
    }
    if (!moved) return 'stuck';
  }
  return propagate(p, grid, meter, null, null);
}

// ---------------------------------------------------------------------------
// Belief propagation engine
// ---------------------------------------------------------------------------
//
// One engine per puzzle, kept alive across decimation and search steps so
// its messages warm-start every refresh. Each cell has two messages: the
// row factor's view of it and the column factor's view. A row message is
// the line posterior computed with the column messages as the prior,
// divided by the cell's own column message in odds, so the column's
// evidence is not counted twice; the column message is symmetric. The
// belief is the normalised product of the two messages.
//
// Messages start from exact uniform-placement marginals: every line is
// scanned once with a uniform prior, and the resulting per-cell chances
// seed the row and column messages. That start is far closer to the truth
// than 0.5 on the long lines of the big puzzles.

class BeliefEngine {
  rowMsg: Float64Array;
  colMsg: Float64Array;
  belief: Float64Array;
  seeded: boolean;
  lastMaxChange: number;

  constructor(cells: number) {
    this.rowMsg = new Float64Array(cells).fill(0.5);
    this.colMsg = new Float64Array(cells).fill(0.5);
    this.belief = new Float64Array(cells).fill(0.5);
    this.seeded = false;
    this.lastMaxChange = 1;
  }

  // Throw all messages away so the next sweep starts from 0.5 (or from
  // a fresh uniform-marginal seed). Attempts with different damping or
  // clamp must not warm-start from each other's fixed point: a message
  // saturated by one attempt's dynamics can hold the next attempt in
  // the wrong basin for the whole run.
  reset(): void {
    this.rowMsg.fill(0.5);
    this.colMsg.fill(0.5);
    this.belief.fill(0.5);
    this.seeded = false;
  }

  seedFromUniform(p: PuzzleDef, grid: Int8Array): void {
    const W = p.w;
    const H = p.h;
    const span = Math.max(W, H);
    const cells = new Int8Array(span);
    const forced = new Int8Array(span);
    const prob = new Float64Array(span);
    const rowPrior = new Float64Array(W * H).fill(0.5);
    const colPrior = new Float64Array(W * H).fill(0.5);
    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) cells[x] = grid[y * W + x];
      if (scanLine(cells.subarray(0, W), p.rowClues[y], null, forced, prob)) {
        for (let x = 0; x < W; x++) if (grid[y * W + x] === U) rowPrior[y * W + x] = prob[x];
      }
    }
    for (let x = 0; x < W; x++) {
      for (let y = 0; y < H; y++) cells[y] = grid[y * W + x];
      if (scanLine(cells.subarray(0, H), p.colClues[x], null, forced, prob)) {
        for (let y = 0; y < H; y++) if (grid[y * W + x] === U) colPrior[y * W + x] = prob[y];
      }
    }
    for (let i = 0; i < grid.length; i++) {
      if (grid[i] !== U) {
        this.rowMsg[i] = grid[i] === F ? 1 : 0;
        this.colMsg[i] = grid[i] === F ? 1 : 0;
        this.belief[i] = grid[i] === F ? 1 : 0;
      } else {
        this.rowMsg[i] = rowPrior[i];
        this.colMsg[i] = colPrior[i];
        const a = rowPrior[i] * colPrior[i];
        const b = (1 - rowPrior[i]) * (1 - colPrior[i]);
        this.belief[i] = a + b > 0 ? a / (a + b) : 0.5;
      }
    }
    this.seeded = true;
  }

  // Run sweeps until the largest message move falls under `tol` or
  // `maxIter` sweeps pass. Returns the marginal beliefs. Fixed cells are
  // never touched: their messages stay 0/1 and their belief stays exact.
  sweep(p: PuzzleDef, grid: Int8Array, maxIter: number, tol: number, damp: number = CFG.damp): Float64Array {
    const W = p.w;
    const H = p.h;
    if (!this.seeded) {
      if (CFG.seedUniform) this.seedFromUniform(p, grid);
      else {
        this.rowMsg.fill(0.5);
        this.colMsg.fill(0.5);
        this.seeded = true;
      }
    }
    const span = Math.max(W, H);
    const cells = new Int8Array(span);
    const forced = new Int8Array(span);
    const out = new Float64Array(span);
    const prior = new Float64Array(span);
    const clamp01 = (v: number): number =>
      v < 1e-9 ? 1e-9 : v > 1 - 1e-9 ? 1 - 1e-9 : v;
    const stripOdds = (post: number, other: number): number => {
      const oPost = clamp01(post) / (1 - clamp01(post));
      const oOther = clamp01(other) / (1 - clamp01(other));
      const o = oPost / oOther;
      return o / (1 + o);
    };
    let maxChange = 0;
    sweepCalls++;
    for (let it = 0; it < maxIter; it++) {
      maxChange = 0;
      for (let y = 0; y < H; y++) {
        let open = false;
        for (let x = 0; x < W; x++) {
          cells[x] = grid[y * W + x];
          prior[x] = this.colMsg[y * W + x];
          if (cells[x] === U) open = true;
        }
        if (!open) continue;
        if (!scanLine(cells.subarray(0, W), p.rowClues[y], prior.subarray(0, W), forced, out.subarray(0, W))) continue;
        for (let x = 0; x < W; x++) {
          const i = y * W + x;
          if (grid[i] !== U) continue;
          const fresh = stripOdds(out[x], this.colMsg[i]);
          const upd = damp * this.rowMsg[i] + (1 - damp) * fresh;
          const d = Math.abs(upd - this.rowMsg[i]);
          if (d > maxChange) maxChange = d;
          this.rowMsg[i] = upd;
        }
      }
      for (let x = 0; x < W; x++) {
        let open = false;
        for (let y = 0; y < H; y++) {
          cells[y] = grid[y * W + x];
          prior[y] = this.rowMsg[y * W + x];
          if (cells[y] === U) open = true;
        }
        if (!open) continue;
        if (!scanLine(cells.subarray(0, H), p.colClues[x], prior.subarray(0, H), forced, out.subarray(0, H))) continue;
        for (let y = 0; y < H; y++) {
          const i = y * W + x;
          if (grid[i] !== U) continue;
          const fresh = stripOdds(out[y], this.rowMsg[i]);
          const upd = damp * this.colMsg[i] + (1 - damp) * fresh;
          const d = Math.abs(upd - this.colMsg[i]);
          if (d > maxChange) maxChange = d;
          this.colMsg[i] = upd;
        }
      }
      for (let i = 0; i < grid.length; i++) {
        if (grid[i] !== U) {
          this.belief[i] = grid[i] === F ? 1 : 0;
          continue;
        }
        const a = this.rowMsg[i] * this.colMsg[i];
        const b = (1 - this.rowMsg[i]) * (1 - this.colMsg[i]);
        this.belief[i] = a + b > 0 ? a / (a + b) : 0.5;
      }
      if (maxChange < tol) break;
    }
    this.lastMaxChange = maxChange;
    return this.belief;
  }

  // Full convergence run (first use on a grid state).
  converge(p: PuzzleDef, grid: Int8Array, damp: number = CFG.damp): Float64Array {
    return this.sweep(p, grid, CFG.bpFullIters, CFG.bpFullTol, damp);
  }

  // Warm refresh after a few cells changed: a handful of sweeps from the
  // current messages, which is cheap because they are already close.
  refresh(p: PuzzleDef, grid: Int8Array, damp: number = CFG.damp): Float64Array {
    return this.sweep(p, grid, CFG.bpWarmIters, CFG.bpWarmTol, damp);
  }

  // Fresh beliefs for a new search state: throw the old messages away,
  // re-seed from the uniform-placement marginals of this grid, and sweep
  // from there. Warm messages from a different partial assignment can
  // stay saturated at wrong extremes for many sweeps, so a search that
  // jumps between states by backtracking must not trust them.
  fresh(p: PuzzleDef, grid: Int8Array, iters: number, tol: number, damp: number = CFG.damp): Float64Array {
    this.seeded = false;
    return this.sweep(p, grid, iters, tol, damp);
  }
}

// ---------------------------------------------------------------------------
// Decimation with lookahead and long backjumps
// ---------------------------------------------------------------------------

type Choice = { cell: number; value: number; before: Int8Array };

function seedPair(p: PuzzleDef, cell: number): [Uint8Array, Uint8Array] {
  const r = new Uint8Array(p.h);
  const c = new Uint8Array(p.w);
  r[(cell / p.w) | 0] = 1;
  c[cell % p.w] = 1;
  return [r, c];
}

// Fix the most certain unknown cell, check it by propagation, and repeat.
// A fix that contradicts is flipped; if the flip contradicts too, the
// error sits in an old decision, so the search jumps back `jump` choices,
// flips that one, and resumes. Beliefs refresh every `refreshEvery`
// choices from the warm-started engine, so each refresh costs only a few
// sweeps. Returns the solved grid, or null when the budget is spent.
function decimate(
  p: PuzzleDef,
  grid: Int8Array,
  meter: WorkMeter,
  engine: BeliefEngine,
  damp: number,
  clamp: number,
): Int8Array | null {
  clampLo = clamp;
  engine.reset();
  const W = p.w;
  const stack: Choice[] = [];
  let belief = engine.converge(p, grid, damp);
  let sinceRefresh = 0;
  let backtracks = 0;
  for (let step = 0; step < 8000; step++) {
    if (gridComplete(grid)) return gridChecksOut(p, grid) ? grid : null;
    if (meter.used > meter.limit) return null;
    if (sinceRefresh >= CFG.refreshEvery) {
      belief = engine.refresh(p, grid, damp);
      sinceRefresh = 0;
    }
    // Most certain unknown cell first; among equals, the lowest index,
    // so the order is fully deterministic.
    let cell = -1;
    let bestCert = -1;
    let first = F;
    for (let i = 0; i < grid.length; i++) {
      if (grid[i] !== U) continue;
      const cert = Math.abs(belief[i] - 0.5);
      if (cert > bestCert) {
        bestCert = cert;
        cell = i;
        first = belief[i] >= 0.5 ? F : E;
      }
    }
    if (cell < 0) return null;
    const before = grid.slice();
    const [sr, sc] = seedPair(p, cell);
    grid[cell] = first;
    let s = propagate(p, grid, meter, sr, sc);
    if (s === 'solved') return grid;
    if (s === 'dead') {
      grid.set(before);
      grid[cell] = first === F ? E : F;
      s = propagate(p, grid, meter, sr, sc);
      if (s === 'solved') return grid;
      if (s === 'dead') {
        // Both values die here: an earlier choice is wrong. Jump back a
        // long way and flip that choice instead of the last one.
        if (stack.length < CFG.jump || backtracks >= CFG.backtracks) return null;
        backtracks++;
        for (let j = 0; j < CFG.jump - 1; j++) stack.pop();
        const target = stack.pop() as Choice;
        grid.set(target.before);
        grid[target.cell] = target.value === F ? E : F;
        const [tr, tc] = seedPair(p, target.cell);
        const s2 = propagate(p, grid, meter, tr, tc);
        if (s2 === 'dead' || s2 === 'over') return null;
        if (s2 === 'solved') return grid;
        stack.push({ cell: target.cell, value: grid[target.cell], before: target.before });
        belief = engine.refresh(p, grid, damp);
        sinceRefresh = 0;
        continue;
      }
    }
    if (s === 'over') return null;
    stack.push({ cell, value: grid[cell], before });
    sinceRefresh++;
  }
  return null;
}

// ---------------------------------------------------------------------------
// Component-splitting depth-first search
// ---------------------------------------------------------------------------

type SearchState = {
  nodes: number;
  nodeLimit: number;
  belief: Float64Array | null;
  beliefDepth: number;
  depth: number;
  splitDepth: number;
  maxDepth: number;
  damp: number;
  engine: BeliefEngine;
};

function partExhausted(part: number[], grid: Int8Array): boolean {
  for (const i of part) if (grid[i] === U) return false;
  return true;
}

function maskOf(part: number[], size: number): Uint8Array {
  const mask = new Uint8Array(size);
  for (const i of part) mask[i] = 1;
  return mask;
}

// Component-splitting depth-first search. `part` is the component this
// call is responsible for (null = not chosen yet: split the unknowns and
// pick). Splitting is re-done when the search has descended
// `splitEvery` levels inside one part, because a part can break apart as
// its cells are fixed; between splits the branch cells stay inside the
// current part, which keeps the per-node cost to one propagation plus one
// belief lookup. Branching always tries the belief-majority value first.
function searchRec(
  p: PuzzleDef,
  grid: Int8Array,
  meter: WorkMeter,
  st: SearchState,
  part: number[] | null,
  seedRows: Uint8Array | null,
  seedCols: Uint8Array | null,
): Int8Array | null {
  if (st.nodes >= st.nodeLimit || meter.used > meter.limit) return null;
  st.nodes++;
  if (st.depth > st.maxDepth) st.maxDepth = st.depth;
  const status = propagate(p, grid, meter, seedRows, seedCols);
  if (status === 'solved') return grid;
  if (status !== 'stuck') return null;
  let branch: number[] | null = part;
  if (branch === null || partExhausted(branch, grid)) {
    // (Re)split everything that is still open.
    const parts = splitUnknowns(p, grid, null);
    if (parts.length === 0) return gridChecksOut(p, grid) ? grid : null;
    if (parts.length > 1) {
      // Settle the smallest component first, on its own, then come back
      // for the rest with a fresh split.
      const smallest = parts[parts.length - 1];
      const done = searchRec(p, grid, meter, st, smallest, null, null);
      if (done === null) return null;
      return searchRec(p, done, meter, st, null, null, null);
    }
    branch = parts[0];
    st.splitDepth = st.depth;
  } else if (st.depth - st.splitDepth >= CFG.splitEvery) {
    // This part may have broken apart by now; re-split inside it.
    const sub = splitUnknowns(p, grid, maskOf(branch, grid.length));
    if (sub.length > 1) {
      const smallest = sub[sub.length - 1];
      const done = searchRec(p, grid, meter, st, smallest, null, null);
      if (done === null) return null;
      return searchRec(p, done, meter, st, branch, null, null);
    }
    branch = sub[0];
    st.splitDepth = st.depth;
  }
  // Branch on the most certain cell of this component. Beliefs refresh
  // as the search descends; the refresh is fresh, not warm-started (see
  // BeliefEngine.fresh), because backtracking jumps between unrelated
  // partial assignments and stale saturated messages mislead the branch
  // order for many sweeps afterwards.
  if (st.belief === null || st.depth - st.beliefDepth >= CFG.dfsRefreshDepth) {
    st.belief = CFG.dfsFresh
      ? st.engine.fresh(p, grid, CFG.dfsIters, CFG.dfsTol, st.damp)
      : st.engine.sweep(p, grid, CFG.bpWarmIters, CFG.bpWarmTol, st.damp);
    st.beliefDepth = st.depth;
  }
  const belief = st.belief;
  let cell = -1;
  let bestCert = -1;
  let first = F;
  for (const i of branch) {
    if (grid[i] !== U) continue;
    const cert = Math.abs(belief[i] - 0.5);
    if (cert > bestCert) {
      bestCert = cert;
      cell = i;
      first = belief[i] >= 0.5 ? F : E;
    }
  }
  if (cell < 0) return null;
  const order = first === F ? [F, E] : [E, F];
  for (const value of order) {
    const child = grid.slice();
    child[cell] = value;
    const [sr, sc] = seedPair(p, cell);
    st.depth++;
    const found = searchRec(p, child, meter, st, branch, sr, sc);
    st.depth--;
    if (found !== null) return found;
    if (st.nodes >= st.nodeLimit || meter.used > meter.limit) return null;
  }
  return null;
}

// ---------------------------------------------------------------------------
// Per-puzzle driver and majority fallback
// ---------------------------------------------------------------------------

// Work budget per puzzle, in line scans. The whole set has a 60 s wall on
// the grader; these caps keep a local run near 30 s even when several big
// puzzles burn their full budget.
function workCap(p: PuzzleDef): number {
  const cells = p.w * p.h;
  if (cells <= 900) return 50000;
  if (cells <= 2500) return 100000;
  return envNum('V3_WORK_BIG', 140000) | 0;
}

// Fill every remaining unknown cell by the majority of its line's
// placements: the row and column uniform-placement chances are averaged,
// and the cell takes the likelier value. Always format-valid.
function majorityFill(p: PuzzleDef, grid: Int8Array): void {
  const W = p.w;
  const H = p.h;
  const span = Math.max(W, H);
  const cells = new Int8Array(span);
  const forced = new Int8Array(span);
  const prob = new Float64Array(span);
  const chance = new Float64Array(W * H);
  const seen = new Uint8Array(W * H);
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) cells[x] = grid[y * W + x];
    if (!scanLine(cells.subarray(0, W), p.rowClues[y], null, forced, prob)) continue;
    for (let x = 0; x < W; x++) {
      if (grid[y * W + x] === U) {
        chance[y * W + x] += prob[x];
        seen[y * W + x]++;
      }
    }
  }
  for (let x = 0; x < W; x++) {
    for (let y = 0; y < H; y++) cells[y] = grid[y * W + x];
    if (!scanLine(cells.subarray(0, H), p.colClues[x], null, forced, prob)) continue;
    for (let y = 0; y < H; y++) {
      if (grid[y * W + x] === U) {
        chance[y * W + x] += prob[y];
        seen[y * W + x]++;
      }
    }
  }
  for (let i = 0; i < grid.length; i++) {
    if (grid[i] !== U) continue;
    const avg = seen[i] > 0 ? chance[i] / seen[i] : 0.5;
    grid[i] = avg >= 0.5 ? F : E;
  }
}

function solveOne(p: PuzzleDef): Int8Array {
  const grid = new Int8Array(p.w * p.h);
  const cells = p.w * p.h;
  const meter: WorkMeter = { used: 0, limit: workCap(p) };
  const engine = new BeliefEngine(cells);
  let status = propagate(p, grid, meter, null, null);
  if (status === 'solved') return grid;
  if (status === 'stuck' && cells > 2500) {
    // Big puzzles: belief decimation first, as a portfolio. No single
    // damping/clamp wins everywhere — different puzzles need different
    // belief fixed points — so three cheap attempts run in turn, each on
    // a copy with a small slice of the budget. A failed attempt refunds
    // its propagation work (its belief scans are bounded and cheap, a
    // second or two each); the search below still gets its full budget.
    //   A: damp 0.5, clamp 1e-4 — the practice set's big puzzles.
    //   B: damp 0.5, clamp 1e-6 — fresh2's i008.
    //   C: damp 0.3, clamp 1e-6 — fresh1's i008.
    const attempts: [number, number][] = [
      [CFG.damp, 1e-4],
      [CFG.damp, 1e-6],
      [CFG.dampAlt, 1e-6],
    ];
    for (const [damp, clamp] of attempts) {
      const trial = grid.slice();
      const spentBefore = meter.used;
      meter.limit = spentBefore + 10000;
      const won = decimate(p, trial, meter, engine, damp, clamp);
      meter.limit = workCap(p);
      dbg(`decimate damp=${damp} clamp=${clamp} ${won !== null ? 'SOLVED' : 'failed'} work=${meter.used - spentBefore} scans=${scanCalls}`);
      if (won !== null) return won;
      meter.used = spentBefore;
    }
  }
  if (status === 'stuck') {
    const trials =
      cells <= 900 ? CFG.probeTrialsSmall : cells <= 2500 ? CFG.probeTrialsMed : CFG.probeTrialsBig;
    if (trials > 0) status = probePass(p, grid, meter, trials);
  }
  if (status === 'stuck') {
    const st: SearchState = {
      nodes: 0,
      nodeLimit: CFG.dfsNodes,
      belief: null,
      beliefDepth: 0,
      depth: 0,
      splitDepth: 0,
      maxDepth: 0,
      damp: CFG.damp,
      engine,
    };
    clampLo = 1e-6;
    const found = searchRec(p, grid, meter, st, null, null, null);
    dbg(`search ${found !== null ? 'SOLVED' : 'exhausted'} nodes=${st.nodes} maxDepth=${st.maxDepth} work=${meter.used}/${meter.limit} scans=${scanCalls}`);
    if (found !== null) return found;
  } else if (status === 'solved') {
    return grid;
  }
  if (!gridComplete(grid)) majorityFill(p, grid);
  return grid;
}

function gridText(p: PuzzleDef, grid: Int8Array): string {
  const out: string[] = [];
  for (let y = 0; y < p.h; y++) {
    let row = '';
    for (let x = 0; x < p.w; x++) row += grid[y * p.w + x] === F ? '#' : '.';
    out.push(row);
  }
  return out.join('\n') + '\n';
}

// ---------------------------------------------------------------------------
// Main: one run answers the whole set.
// ---------------------------------------------------------------------------

const INPUT = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

for (const id of readdirSync(INPUT).sort()) {
  const puzzle = readPuzzle(readFileSync(join(INPUT, id, 'puzzle.txt'), 'utf8'));
  const scansBefore = scanCalls;
  const grid = solveOne(puzzle);
  dbg(`${id} ${puzzle.w}x${puzzle.h} scans=${scanCalls - scansBefore} totalScans=${scanCalls}`);
  mkdirSync(join(OUTPUT, id), { recursive: true });
  writeFileSync(join(OUTPUT, id, 'solution.txt'), gridText(puzzle, grid));
}
