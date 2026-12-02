// Nonogram solver — exact line DP + constraint propagation + DFS backtracking,
// with coordinate-descent local search for loose puzzles.
//
// One run answers all 10 instances of a set: it reads /input/<id>/puzzle.txt and
// writes /output/<id>/solution.txt ('#' filled, '.' empty, one line per row).
//
// Design:
//   * Line solver: a small automaton DP over (block, offset) states, kept
//     sparse — only live states are carried. For every cell it computes
//     exactly whether it can be filled / empty in some placement consistent
//     with the clue and the cells already known. The same automaton also
//     counts placements exactly (chooseBranchLine) and samples /
//     cheapest-places placements (local search).
//   * Propagation: a work queue of rows/columns; a forced cell re-queues the
//     crossing line, until a fixed point, a contradiction, or a solved grid.
//     A line is never re-solved for a pattern it already saw, and solved
//     lines are memoised by pattern, so repeated work across branches is
//     nearly free.
//   * Tight puzzles (few placements per line): DFS with probing (placement
//     probing + cell probing) and placement branching on the line with the
//     fewest placements (counted exactly by the DP).
//   * Loose puzzles (thousands of placements per line — line solving alone
//     leaves almost every cell unknown, so DFS cannot prune): coordinate
//     descent over row placements. Every row stays a valid placement; the
//     total column distance (run-length difference) is driven to zero by
//     re-optimising one row at a time with the min-cost placement DP,
//     with perturbations and restarts when a sweep stalls.
//   * Budgeting is by WORK, never by the wall clock: a global search-node
//     budget shared by the set, spent smallest puzzle first, with a per-puzzle
//     cap so one hard puzzle cannot starve the rest. The program never reads
//     the clock (its only randomness is a PRNG seeded per puzzle from its
//     dimensions), so two runs on the same set write identical bytes. Every
//     puzzle always gets a correctly formatted grid, even if unsolved
//     (unknowns written as '.').
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

// Search-node budget for the whole set (work, not time). Small puzzles are
// solved first; each puzzle also has its own cap. (Env overrides are for
// local testing only; the grader never sets them.)
const TOTAL_NODE_BUDGET = Number(process.env.NONO_TOTAL_NODES ?? 70000);
const PER_PUZZLE_NODE_CAP = Number(process.env.NONO_PER_PUZZLE_NODES ?? 20000);
// Most placements a branching line may have to be enumerated whole; above
// this, branch over a seeded sample of placements instead.
const MAX_ENUM_PLACEMENTS = 20000;
// How many sampled placements to branch over for a very bushy line.
const SAMPLE_PLACEMENTS = 64;
// Most placements a probed line may have; probing a bushier line costs more
// trial propagations than it is worth.
const MAX_PROBE_PLACEMENTS = 32;
// How many of the fewest-unknown lines to consider when picking a branch line.
const BRANCH_CANDIDATES = 4;
// Most unknown cells to trial in one cell-probing round.
const MAX_PROBE_CELLS = 64;

// ---------------------------------------------------------------------------
// Exact line solver (sparse automaton DP)
// ---------------------------------------------------------------------------

// States of the clue automaton: (j, o) where j is the block index (0..k) and
// o is the offset inside block j (0 = between blocks, i.e. the cell is empty).
// Transitions: (j,0) --empty--> (j,0), --filled--> (j,1); (j,o) with
// 0<o<clue[j] --filled--> (j,o+1); (j,clue[j]) --empty--> (j+1,0).
// Accepting states after the last cell: (k,0), or (k-1,clue[k-1]) when the
// last block ends exactly on the last cell.
class LineSolver {
  constructor(clue, n) {
    this.n = n;
    this.k = clue.length;
    this.clue = clue;
    this.stateIndex = new Map();
    this.states = [];
    const add = (j, o) => {
      const key = j + ',' + o;
      if (!this.stateIndex.has(key)) {
        this.stateIndex.set(key, this.states.length);
        this.states.push([j, o]);
      }
      return this.stateIndex.get(key);
    };
    for (let j = 0; j <= this.k; j++) add(j, 0);
    for (let j = 0; j < this.k; j++) {
      for (let o = 1; o <= clue[j]; o++) add(j, o);
    }
    const S = this.states.length;
    this.S = S;
    this.transEmpty = new Int16Array(S).fill(-1);
    this.transFilled = new Int16Array(S).fill(-1);
    for (let s = 0; s < S; s++) {
      const [j, o] = this.states[s];
      if (o === 0) {
        this.transEmpty[s] = add(j, 0);
        if (j < this.k) this.transFilled[s] = add(j, 1);
      } else if (o < clue[j]) {
        this.transFilled[s] = add(j, o + 1);
      } else {
        this.transEmpty[s] = add(j + 1, 0);
      }
    }
    this.accepting = [];
    for (let s = 0; s < S; s++) {
      const [j, o] = this.states[s];
      if ((j === this.k && o === 0) || (this.k > 0 && j === this.k - 1 && o === clue[this.k - 1])) {
        this.accepting.push(s);
      }
    }
    this.startState = add(0, 0);
    // Predecessors per state, split by the cell value that takes the step.
    this.predEmpty = Array.from({ length: S }, () => []);
    this.predFilled = Array.from({ length: S }, () => []);
    for (let s = 0; s < S; s++) {
      if (this.transEmpty[s] >= 0) this.predEmpty[this.transEmpty[s]].push(s);
      if (this.transFilled[s] >= 0) this.predFilled[this.transFilled[s]].push(s);
    }
    // Scratch, reused across calls.
    this.fwdAt = [];
    this.fwdLen = new Int16Array(n + 1);
    this.bwdAt = [];
    this.bwdLen = new Int16Array(n + 1);
    for (let p = 0; p <= n; p++) {
      this.fwdAt.push(new Int16Array(S));
      this.bwdAt.push(new Int16Array(S));
    }
    this.markF = new Int32Array(S);
    this.markB = new Int32Array(S);
    this.markP = new Int32Array(S);
    this.markN = new Int32Array(S);
    this.markCounter = 0;
    // Scratch for placement counting.
    this.countCur = new Float64Array(S);
    this.countNxt = new Float64Array(S);
  }

  // Solve one line in place. `line` is an Int8Array of length n holding
  // UNKNOWN/FILLED/EMPTY. Returns 'ok' (no contradiction; forced cells were
  // written into `line`, and `changed` lists their positions) or 'contra'.
  solve(line, changed) {
    const { n, transEmpty, transFilled, fwdAt, fwdLen, bwdAt, bwdLen } = this;
    changed.length = 0;
    // Stamp marks for this call: 4 per cell (forward, backward, 2 per cell).
    let mark = this.markCounter;
    this.markCounter += 4 * n + 8;
    if (this.markCounter > 1e9) {
      this.markF.fill(0);
      this.markB.fill(0);
      this.markP.fill(0);
      this.markN.fill(0);
      mark = 1;
      this.markCounter = 4 * n + 9;
    }
    // Forward reachable states before each cell (sparse lists).
    fwdAt[0][0] = this.startState;
    fwdLen[0] = 1;
    for (let p = 0; p < n; p++) {
      const v = line[p];
      const cur = fwdAt[p];
      const curLen = fwdLen[p];
      const nxt = fwdAt[p + 1];
      let len = 0;
      const m = ++mark;
      const seen = this.markF;
      for (let i = 0; i < curLen; i++) {
        const s = cur[i];
        if (v !== FILLED) {
          const t = transEmpty[s];
          if (t >= 0 && seen[t] !== m) {
            seen[t] = m;
            nxt[len++] = t;
          }
        }
        if (v !== EMPTY) {
          const t = transFilled[s];
          if (t >= 0 && seen[t] !== m) {
            seen[t] = m;
            nxt[len++] = t;
          }
        }
      }
      fwdLen[p + 1] = len;
    }
    // Backward: states before each cell from which the line can still complete.
    const last = bwdAt[n];
    for (let i = 0; i < this.accepting.length; i++) last[i] = this.accepting[i];
    bwdLen[n] = this.accepting.length;
    for (let p = n - 1; p >= 0; p--) {
      const v = line[p];
      const nxt = bwdAt[p + 1];
      const nxtLen = bwdLen[p + 1];
      const cur = bwdAt[p];
      let len = 0;
      const m = ++mark;
      const seen = this.markB;
      for (let i = 0; i < nxtLen; i++) {
        const t = nxt[i];
        if (v !== FILLED) {
          const preds = this.predEmpty[t];
          for (let j = 0; j < preds.length; j++) {
            const s = preds[j];
            if (seen[s] !== m) {
              seen[s] = m;
              cur[len++] = s;
            }
          }
        }
        if (v !== EMPTY) {
          const preds = this.predFilled[t];
          for (let j = 0; j < preds.length; j++) {
            const s = preds[j];
            if (seen[s] !== m) {
              seen[s] = m;
              cur[len++] = s;
            }
          }
        }
      }
      bwdLen[p] = len;
    }
    // Per-cell forced values.
    for (let p = 0; p < n; p++) {
      const v = line[p];
      const markP = ++mark;
      const here = this.markP;
      const bwdHere = bwdAt[p];
      for (let i = 0; i < bwdLen[p]; i++) here[bwdHere[i]] = markP;
      const markN = ++mark;
      const next = this.markN;
      const bwdNext = bwdAt[p + 1];
      for (let i = 0; i < bwdLen[p + 1]; i++) next[bwdNext[i]] = markN;
      let canFill = false;
      let canEmpty = false;
      const fwdHere = fwdAt[p];
      for (let i = 0; i < fwdLen[p]; i++) {
        const s = fwdHere[i];
        if (here[s] !== markP) continue;
        if (v !== EMPTY) {
          const t = transFilled[s];
          if (t >= 0 && next[t] === markN) canFill = true;
        }
        if (v !== FILLED) {
          const t = transEmpty[s];
          if (t >= 0 && next[t] === markN) canEmpty = true;
        }
        if (canFill && canEmpty) break;
      }
      if (!canFill && !canEmpty) return 'contra';
      if (v === UNKNOWN) {
        if (canFill && !canEmpty) {
          line[p] = FILLED;
          changed.push(p);
        } else if (!canFill && canEmpty) {
          line[p] = EMPTY;
          changed.push(p);
        }
      }
    }
    return 'ok';
  }

  // Exact number of placements consistent with the line's known cells
  // (a forward count DP over the automaton; 0 means contradiction).
  countPlacements(line) {
    const { n, S, transEmpty, transFilled } = this;
    const cur = this.countCur;
    const nxt = this.countNxt;
    cur.fill(0);
    cur[this.startState] = 1;
    for (let p = 0; p < n; p++) {
      nxt.fill(0);
      const v = line[p];
      for (let s = 0; s < S; s++) {
        const c = cur[s];
        if (c === 0) continue;
        if (v !== FILLED) {
          const t = transEmpty[s];
          if (t >= 0) nxt[t] += c;
        }
        if (v !== EMPTY) {
          const t = transFilled[s];
          if (t >= 0) nxt[t] += c;
        }
      }
      cur.set(nxt);
    }
    let total = 0;
    for (const s of this.accepting) total += cur[s];
    return total;
  }

  // Sample one placement uniformly at random among those consistent with
  // the line's known cells (backward completion counts + a seeded RNG).
  // Returns an Int8Array (1 = filled, 0 = empty), or null when none exists.
  samplePlacement(line, rng) {
    const { n, S, transEmpty, transFilled } = this;
    const bwd = new Float64Array((n + 1) * S);
    for (const s of this.accepting) bwd[n * S + s] = 1;
    for (let p = n - 1; p >= 0; p--) {
      const v = line[p];
      for (let s = 0; s < S; s++) {
        let total = 0;
        if (v !== FILLED) {
          const t = transEmpty[s];
          if (t >= 0) total += bwd[(p + 1) * S + t];
        }
        if (v !== EMPTY) {
          const t = transFilled[s];
          if (t >= 0) total += bwd[(p + 1) * S + t];
        }
        bwd[p * S + s] = total;
      }
    }
    if (bwd[this.startState] === 0) return null;
    const out = new Int8Array(n);
    let s = this.startState;
    for (let p = 0; p < n; p++) {
      const v = line[p];
      let wEmpty = 0;
      let wFilled = 0;
      let tEmpty = -1;
      let tFilled = -1;
      if (v !== FILLED) {
        tEmpty = transEmpty[s];
        if (tEmpty >= 0) wEmpty = bwd[(p + 1) * S + tEmpty];
      }
      if (v !== EMPTY) {
        tFilled = transFilled[s];
        if (tFilled >= 0) wFilled = bwd[(p + 1) * S + tFilled];
      }
      if (wEmpty + wFilled === 0) return null;
      if (rng() * (wEmpty + wFilled) < wEmpty) {
        out[p] = 0;
        s = tEmpty;
      } else {
        out[p] = 1;
        s = tFilled;
      }
    }
    return out;
  }

  // Min-cost placement: costFilled[x] / costEmpty[x] are the costs of
  // setting cell x to filled / empty. Only placements consistent with
  // `line`'s known cells are considered. Returns { placement, cost } of the
  // cheapest placement, or null when none exists. (Forward DP over the
  // automaton with backtracking.)
  bestPlacement(line, costFilled, costEmpty) {
    const { n, S, transEmpty, transFilled } = this;
    const INF = Infinity;
    const fwd = new Float64Array((n + 1) * S).fill(INF);
    const choice = new Int8Array((n + 1) * S).fill(-1);
    const prev = new Int16Array((n + 1) * S).fill(-1);
    fwd[this.startState] = 0;
    for (let p = 0; p < n; p++) {
      const v = line[p];
      for (let s = 0; s < S; s++) {
        const base = fwd[p * S + s];
        if (base === INF) continue;
        if (v !== FILLED) {
          const t = transEmpty[s];
          if (t >= 0) {
            const nc = base + costEmpty[p];
            if (nc < fwd[(p + 1) * S + t]) {
              fwd[(p + 1) * S + t] = nc;
              choice[(p + 1) * S + t] = 0;
              prev[(p + 1) * S + t] = s;
            }
          }
        }
        if (v !== EMPTY) {
          const t = transFilled[s];
          if (t >= 0) {
            const nc = base + costFilled[p];
            if (nc < fwd[(p + 1) * S + t]) {
              fwd[(p + 1) * S + t] = nc;
              choice[(p + 1) * S + t] = 1;
              prev[(p + 1) * S + t] = s;
            }
          }
        }
      }
    }
    let bestS = -1;
    let bestCost = INF;
    for (const s of this.accepting) {
      const c = fwd[n * S + s];
      if (c < bestCost) {
        bestCost = c;
        bestS = s;
      }
    }
    if (bestS < 0) return null;
    const placement = new Int8Array(n);
    let s = bestS;
    for (let p = n; p > 0; p--) {
      placement[p - 1] = choice[p * S + s];
      s = prev[p * S + s];
    }
    return { placement, cost: bestCost };
  }
}

// Deterministic PRNG (mulberry32); the seed is fixed per puzzle, never the
// clock, so two runs sample identically.
function mulberry32(seed) {
  let a = seed >>> 0;
  return function () {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// ---------------------------------------------------------------------------
// Placement enumeration for one line (used only for branching).
// ---------------------------------------------------------------------------

// Enumerate every placement of `clue` in a line of length n that agrees with
// the known cells of `cells` (UNKNOWN/FILLED/EMPTY). Placements are written
// into `out` as Int8Array copies (1 = filled, 0 = empty). Stops as soon as
// more than `limit` placements exist and returns limit + 1 in that case
// (the partial list in `out` is then meaningless).
function enumPlacements(clue, cells, n, limit, out) {
  const k = clue.length;
  const placement = new Int8Array(n);
  let count = 0;
  let over = false;
  const rec = (bi, pos) => {
    if (over) return;
    if (bi === k) {
      for (let p = pos; p < n; p++) {
        if (cells[p] === FILLED) return;
        placement[p] = 0;
      }
      count++;
      if (count > limit) {
        over = true;
        return;
      }
      out.push(placement.slice());
      return;
    }
    let minLen = 0;
    for (let j = bi; j < k; j++) minLen += clue[j];
    const maxStart = n - (minLen + (k - bi - 1));
    const len = clue[bi];
    for (let s = pos; s <= maxStart; s++) {
      if (over) return;
      // Gap [pos, s) must hold no filled cell.
      let ok = true;
      for (let p = pos; p < s; p++) {
        if (cells[p] === FILLED) {
          ok = false;
          break;
        }
        placement[p] = 0;
      }
      if (!ok) break; // a larger start keeps this filled cell in the gap too
      // Block [s, s+len) must hold no empty cell.
      for (let p = s; p < s + len; p++) {
        if (cells[p] === EMPTY) {
          ok = false;
          break;
        }
        placement[p] = 1;
      }
      if (!ok) continue; // a later start may put this empty cell in a gap
      // Separator cell after the block must not be filled.
      const sep = s + len;
      if (sep < n) {
        if (cells[sep] === FILLED) continue;
        placement[sep] = 0;
      }
      rec(bi + 1, sep + 1);
    }
  };
  rec(0, 0);
  return over ? limit + 1 : count;
}

// ---------------------------------------------------------------------------
// Puzzle solver: propagation + DFS
// ---------------------------------------------------------------------------

class Puzzle {
  constructor(width, height, rows, cols) {
    this.W = width;
    this.H = height;
    this.rows = rows;
    this.cols = cols;
    this.grid = new Int8Array(width * height); // UNKNOWN everywhere
    this.unknown = width * height;
    this.rowUnknown = new Int16Array(height).fill(width);
    this.colUnknown = new Int16Array(width).fill(height);
    this.rowSolvers = rows.map((c) => new LineSolver(c, width));
    this.colSolvers = cols.map((c) => new LineSolver(c, height));
    // Stamp: how many cells of the line were known at its last solve.
    this.rowStamp = new Int16Array(height).fill(-1);
    this.colStamp = new Int16Array(width).fill(-1);
    this.rowDirty = new Uint8Array(height).fill(1);
    this.colDirty = new Uint8Array(width).fill(1);
    this.queue = [];
    for (let y = 0; y < height; y++) this.queue.push(y); // row y
    for (let x = 0; x < width; x++) this.queue.push(height + x); // col x
    this.qhead = 0;
    this.lineScratch = new Int8Array(Math.max(width, height));
    this.changed = [];
    // Memo: line pattern -> forced cells (or 'contra'). A line's solve
    // depends only on its clue (fixed per line) and its known pattern, so a
    // result stays valid across branches and restores.
    this.memo = new Map();
    // Seeded RNG for placement sampling; fixed per puzzle, never the clock.
    this.rng = mulberry32((width * 1000003 + height * 9176 + 12345) >>> 0);
    this.nodes = 0;
    this.aborted = false;
  }

  markRow(y) {
    if (!this.rowDirty[y]) {
      this.rowDirty[y] = 1;
      this.queue.push(y);
    }
  }

  markCol(x) {
    if (!this.colDirty[x]) {
      this.colDirty[x] = 1;
      this.queue.push(this.H + x);
    }
  }

  setCell(idx, value) {
    this.grid[idx] = value;
    this.unknown--;
    this.rowUnknown[Math.floor(idx / this.W)]--;
    this.colUnknown[idx % this.W]--;
  }

  // Solve one line (row `index` when isRow, else column `index`) if its
  // pattern changed since its last solve; apply forced cells to the grid.
  // Returns 'ok' | 'contra'.
  solveLine(isRow, index) {
    const { W, H, grid } = this;
    if (isRow) {
      const known = W - this.rowUnknown[index];
      if (this.rowStamp[index] === known) return 'ok';
      const row = grid.subarray(index * W, (index + 1) * W);
      let key = 'r' + index + ':';
      for (let x = 0; x < W; x++) key += row[x];
      const hit = this.memo.get(key);
      if (hit === 'contra') return 'contra';
      if (hit) {
        for (let i = 0; i < hit.length; i++) {
          const entry = hit[i];
          this.setCell(index * W + entry[0], entry[1]);
          this.markCol(entry[0]);
        }
      } else {
        if (this.rowSolvers[index].solve(row, this.changed) === 'contra') {
          if (this.memo.size < 200000) this.memo.set(key, 'contra');
          return 'contra';
        }
        const forced = [];
        for (const x of this.changed) {
          forced.push([x, row[x]]);
          this.setCell(index * W + x, row[x]);
          this.markCol(x);
        }
        if (this.memo.size < 200000) this.memo.set(key, forced);
      }
      this.rowStamp[index] = W - this.rowUnknown[index];
      return 'ok';
    }
    const known = H - this.colUnknown[index];
    if (this.colStamp[index] === known) return 'ok';
    const col = this.lineScratch.subarray(0, H);
    for (let y = 0; y < H; y++) col[y] = grid[y * W + index];
    let key = 'c' + index + ':';
    for (let y = 0; y < H; y++) key += col[y];
    const hit = this.memo.get(key);
    if (hit === 'contra') return 'contra';
    if (hit) {
      for (let i = 0; i < hit.length; i++) {
        const entry = hit[i];
        this.setCell(entry[0] * W + index, entry[1]);
        this.markRow(entry[0]);
      }
    } else {
      if (this.colSolvers[index].solve(col, this.changed) === 'contra') {
        if (this.memo.size < 200000) this.memo.set(key, 'contra');
        return 'contra';
      }
      const forced = [];
      for (const y of this.changed) {
        forced.push([y, col[y]]);
        this.setCell(y * W + index, col[y]);
        this.markRow(y);
      }
      if (this.memo.size < 200000) this.memo.set(key, forced);
    }
    this.colStamp[index] = H - this.colUnknown[index];
    return 'ok';
  }

  // Propagate to a fixed point. Returns 'solved' | 'stuck' | 'contra'.
  propagate() {
    const { H } = this;
    while (this.qhead < this.queue.length) {
      const item = this.queue[this.qhead++];
      if (item < H) {
        const y = item;
        this.rowDirty[y] = 0;
        if (this.solveLine(true, y) === 'contra') return 'contra';
      } else {
        const x = item - H;
        this.colDirty[x] = 0;
        if (this.solveLine(false, x) === 'contra') return 'contra';
      }
    }
    // Queue drained: drop the consumed prefix so snapshots stay small.
    this.queue.length = 0;
    this.qhead = 0;
    // Only solved once every line has been verified with its final pattern:
    // the last cell set may have left its row/column unchecked.
    return this.unknown === 0 ? 'solved' : 'stuck';
  }

  // Read one line's current cells into a fresh Int8Array.
  readLine(isRow, index) {
    const { W, H, grid } = this;
    if (isRow) return grid.slice(index * W, (index + 1) * W);
    const col = new Int8Array(H);
    for (let y = 0; y < H; y++) col[y] = grid[y * W + index];
    return col;
  }

  // Apply a whole placement to a line, marking the row/column dirty.
  applyPlacement(isRow, index, placement) {
    const { W, H } = this;
    if (isRow) {
      for (let x = 0; x < W; x++) {
        const idx = index * W + x;
        if (this.grid[idx] === UNKNOWN) {
          this.setCell(idx, placement[x] ? FILLED : EMPTY);
          this.markCol(x);
        }
      }
      this.markRow(index);
    } else {
      for (let y = 0; y < H; y++) {
        const idx = y * W + index;
        if (this.grid[idx] === UNKNOWN) {
          this.setCell(idx, placement[y] ? FILLED : EMPTY);
          this.markRow(y);
        }
      }
      this.markCol(index);
    }
  }

  // Snapshot the mutable search state.
  snapshot() {
    return {
      grid: this.grid.slice(),
      unknown: this.unknown,
      rowUnknown: this.rowUnknown.slice(),
      colUnknown: this.colUnknown.slice(),
      rowStamp: this.rowStamp.slice(),
      colStamp: this.colStamp.slice(),
      rowDirty: this.rowDirty.slice(),
      colDirty: this.colDirty.slice(),
      queue: this.queue.slice(),
      qhead: this.qhead,
    };
  }

  restore(snap) {
    this.grid.set(snap.grid);
    this.unknown = snap.unknown;
    this.rowUnknown.set(snap.rowUnknown);
    this.colUnknown.set(snap.colUnknown);
    this.rowStamp.set(snap.rowStamp);
    this.colStamp.set(snap.colStamp);
    this.rowDirty.set(snap.rowDirty);
    this.colDirty.set(snap.colDirty);
    this.queue = snap.queue.slice();
    this.qhead = snap.qhead;
  }

  // Choose the branching line: the line (row or column) with the fewest
  // placements consistent with its known cells, counted exactly by the line
  // DP (cheap: one count pass per line). Ties go to fewer unknown cells,
  // then rows before columns, then the lowest index. Returns
  // { isRow, index, count, unknown }, or null when nothing is unknown.
  chooseBranchLine() {
    const { W, H } = this;
    let best = null;
    for (let y = 0; y < H; y++) {
      if (this.rowUnknown[y] === 0) continue;
      const cells = this.grid.subarray(y * W, (y + 1) * W);
      const count = this.rowSolvers[y].countPlacements(cells);
      const cand = { isRow: true, index: y, count, unknown: this.rowUnknown[y] };
      if (!best || count < best.count || (count === best.count && cand.unknown < best.unknown)) best = cand;
      if (best.count <= 1) return best;
    }
    for (let x = 0; x < W; x++) {
      if (this.colUnknown[x] === 0) continue;
      const col = this.lineScratch.subarray(0, H);
      for (let y = 0; y < H; y++) col[y] = this.grid[y * W + x];
      const count = this.colSolvers[x].countPlacements(col);
      const cand = { isRow: false, index: x, count, unknown: this.colUnknown[x] };
      if (!best || count < best.count || (count === best.count && cand.unknown < best.unknown)) best = cand;
      if (best.count <= 1) return best;
    }
    return best;
  }

  // The placements of a line to branch over: the whole list when the count
  // is enumerable, else a seeded sample of distinct placements.
  branchPlacements(line) {
    const cells = this.readLine(line.isRow, line.index);
    const clue = line.isRow ? this.rows[line.index] : this.cols[line.index];
    const solver = line.isRow ? this.rowSolvers[line.index] : this.colSolvers[line.index];
    const n = line.isRow ? this.W : this.H;
    if (line.count <= MAX_ENUM_PLACEMENTS) {
      const placements = [];
      enumPlacements(clue, cells, n, MAX_ENUM_PLACEMENTS, placements);
      return placements;
    }
    const placements = [];
    const seen = new Set();
    for (let i = 0; i < SAMPLE_PLACEMENTS * 2 && placements.length < SAMPLE_PLACEMENTS; i++) {
      const p = solver.samplePlacement(cells, this.rng);
      if (!p) break;
      const key = p.join(',');
      if (!seen.has(key)) {
        seen.add(key);
        placements.push(p);
      }
    }
    return placements;
  }

  // One probing round on the branching line: trial-propagate every placement;
  // placements that contradict are discarded, cells equal in all survivors
  // are forced. Returns 'solved' | 'contra' | 'stall' | 'abort' | 'progress'.
  // Assumes the grid is at a propagation fixed point. Each trial propagation
  // costs one node of the work budget.
  probeOnce(budget) {
    const choice = this.chooseBranchLine();
    if (!choice) return 'solved';
    if (choice.count > MAX_PROBE_PLACEMENTS) return 'stall';
    const placements = this.branchPlacements(choice);
    const snap = this.snapshot();
    const survivors = [];
    for (const placement of placements) {
      if (budget.nodesLeft <= 0) {
        this.aborted = true;
        this.restore(snap);
        return 'abort';
      }
      budget.nodesLeft--;
      this.restore(snap);
      this.applyPlacement(choice.isRow, choice.index, placement);
      const status = this.propagate();
      if (status === 'solved') return 'solved';
      if (status === 'stuck') survivors.push(placement);
      // 'contra' discards the placement.
    }
    this.restore(snap);
    if (survivors.length === 0) return 'contra';
    if (survivors.length === 1) {
      this.applyPlacement(choice.isRow, choice.index, survivors[0]);
      return 'progress';
    }
    // Force the cells every surviving placement agrees on.
    const n = choice.isRow ? this.W : this.H;
    let forced = 0;
    for (let p = 0; p < n; p++) {
      const v0 = survivors[0][p];
      let same = true;
      for (let i = 1; i < survivors.length; i++) {
        if (survivors[i][p] !== v0) {
          same = false;
          break;
        }
      }
      if (!same) continue;
      const idx = choice.isRow ? choice.index * this.W + p : p * this.W + choice.index;
      if (this.grid[idx] === UNKNOWN) {
        this.setCell(idx, v0 ? FILLED : EMPTY);
        this.markRow(Math.floor(idx / this.W));
        this.markCol(idx % this.W);
        forced++;
      }
    }
    if (forced === 0) return 'stall';
    if (choice.isRow) this.markRow(choice.index);
    else this.markCol(choice.index);
    return 'progress';
  }

  // Cell probing: for unknown cells of the most-constrained lines, trial
  // both values with propagation; a value that contradicts forces the other.
  // Returns 'solved' | 'contra' | 'stall' | 'abort' | 'progress'. Assumes
  // the grid is at a propagation fixed point. Each trial costs one node of
  // the work budget.
  probeCells(budget) {
    const { W, H, grid } = this;
    const lines = [];
    for (let y = 0; y < H; y++) {
      if (this.rowUnknown[y] > 0) lines.push({ isRow: true, index: y, unknown: this.rowUnknown[y] });
    }
    for (let x = 0; x < W; x++) {
      if (this.colUnknown[x] > 0) lines.push({ isRow: false, index: x, unknown: this.colUnknown[x] });
    }
    if (lines.length === 0) return 'solved';
    lines.sort((a, b) => a.unknown - b.unknown || (a.isRow === b.isRow ? a.index - b.index : a.isRow ? -1 : 1));
    const cells = [];
    const seen = new Set();
    for (const L of lines.slice(0, BRANCH_CANDIDATES)) {
      if (L.isRow) {
        for (let x = 0; x < W && cells.length < MAX_PROBE_CELLS; x++) {
          const idx = L.index * W + x;
          if (grid[idx] === UNKNOWN && !seen.has(idx)) {
            seen.add(idx);
            cells.push(idx);
          }
        }
      } else {
        for (let y = 0; y < H && cells.length < MAX_PROBE_CELLS; y++) {
          const idx = y * W + L.index;
          if (grid[idx] === UNKNOWN && !seen.has(idx)) {
            seen.add(idx);
            cells.push(idx);
          }
        }
      }
      if (cells.length >= MAX_PROBE_CELLS) break;
    }
    if (cells.length === 0) return 'solved';
    let snap = this.snapshot();
    let forcedAny = false;
    for (const idx of cells) {
      if (grid[idx] !== UNKNOWN) continue;
      let contraFilled = false;
      let contraEmpty = false;
      for (const value of [FILLED, EMPTY]) {
        if (budget.nodesLeft <= 0) {
          this.aborted = true;
          this.restore(snap);
          return 'abort';
        }
        budget.nodesLeft--;
        this.restore(snap);
        this.setCell(idx, value);
        this.markRow(Math.floor(idx / W));
        this.markCol(idx % W);
        const st = this.propagate();
        if (st === 'solved') return 'solved';
        if (st === 'contra') {
          if (value === FILLED) contraFilled = true;
          else contraEmpty = true;
        }
      }
      this.restore(snap);
      if (contraFilled && contraEmpty) return 'contra';
      if (contraFilled) {
        this.setCell(idx, EMPTY);
        this.markRow(Math.floor(idx / W));
        this.markCol(idx % W);
        forcedAny = true;
        snap = this.snapshot();
      } else if (contraEmpty) {
        this.setCell(idx, FILLED);
        this.markRow(Math.floor(idx / W));
        this.markCol(idx % W);
        forcedAny = true;
        snap = this.snapshot();
      }
    }
    this.restore(snap);
    return forcedAny ? 'progress' : 'stall';
  }

  // DFS with full propagation at every node. `budget` is a shared
  // { nodesLeft } counter. Returns true when solved.
  search(budget) {
    let status = this.propagate();
    if (status === 'solved') return true;
    if (status === 'contra') return false;
    // Probing loop: force cells by trial propagation until it stalls.
    // Probing only pays on tight puzzles (few placements per line); on loose
    // puzzles it burns the budget forcing almost nothing, so skip it there.
    for (;;) {
      if (budget.nodesLeft <= 0) {
        this.aborted = true;
        return false;
      }
      const tight = this.chooseBranchLine();
      if (!tight) return true;
      if (tight.count > MAX_PROBE_PLACEMENTS) break;
      let r = this.probeOnce(budget);
      if (r === 'solved') return true;
      if (r === 'contra') return false;
      if (r === 'abort') return false;
      if (r === 'progress') {
        status = this.propagate();
        if (status === 'solved') return true;
        if (status === 'contra') return false;
        continue;
      }
      r = this.probeCells(budget);
      if (r === 'solved') return true;
      if (r === 'contra') return false;
      if (r === 'abort') return false;
      if (r === 'stall') break;
      status = this.propagate();
      if (status === 'solved') return true;
      if (status === 'contra') return false;
    }
    if (budget.nodesLeft <= 0) {
      this.aborted = true;
      return false;
    }
    budget.nodesLeft--;
    this.nodes++;
    const line = this.chooseBranchLine();
    if (!line) return false;
    const snap = this.snapshot();
    const placements = this.branchPlacements(line);
    if (placements.length >= 2) {
      // Branch over placements of the most constrained line.
      for (const placement of placements) {
        this.restore(snap);
        this.applyPlacement(line.isRow, line.index, placement);
        if (this.search(budget)) return true;
        if (this.aborted) {
          this.restore(snap);
          return false;
        }
      }
    } else if (placements.length === 1) {
      // Only one placement (sampled or enumerated): it is forced.
      this.restore(snap);
      this.applyPlacement(line.isRow, line.index, placements[0]);
      if (this.search(budget)) return true;
      if (this.aborted) {
        this.restore(snap);
        return false;
      }
    } else {
      // No placement found (should not happen at a fixed point): fall back
      // to branching on one cell of the line, filled first.
      let idx = -1;
      if (line.isRow) {
        for (let x = 0; x < this.W; x++) {
          if (this.grid[line.index * this.W + x] === UNKNOWN) {
            idx = line.index * this.W + x;
            break;
          }
        }
      } else {
        for (let y = 0; y < this.H; y++) {
          if (this.grid[y * this.W + line.index] === UNKNOWN) {
            idx = y * this.W + line.index;
            break;
          }
        }
      }
      if (idx < 0) {
        this.restore(snap);
        return false;
      }
      for (const value of [FILLED, EMPTY]) {
        this.restore(snap);
        this.setCell(idx, value);
        this.markRow(Math.floor(idx / this.W));
        this.markCol(idx % this.W);
        if (this.search(budget)) return true;
        if (this.aborted) {
          this.restore(snap);
          return false;
        }
      }
    }
    this.restore(snap);
    return false;
  }

  // Local search for loose puzzles (min-conflicts over row placements).
  // A loose puzzle has thousands of placements per line, so DFS branching
  // cannot prune: instead keep every row satisfied by construction (a
  // placement per row) and drive the number of violated columns to zero by
  // resampling rows. Each move costs one node of the work budget. Forced
  // cells from propagation are never moved. Returns true when solved.
  // Local search for loose puzzles (coordinate descent over row placements).
  // A loose puzzle has thousands of placements per line, so DFS branching
  // cannot prune: instead keep every row satisfied by construction (a
  // placement per row) and drive the total column distance to zero. Each
  // move re-optimises one row exactly: for every cell, the gain of flipping
  // it is the change in its column's distance, and the cheapest placement
  // under those gains is found by a min-cost DP over the row automaton
  // (LineSolver.bestPlacement). A sweep re-optimises every row once; when a
  // sweep improves nothing, a few rows are perturbed, and after several
  // fruitless perturbations the grid is restarted. Forced cells from
  // propagation are never moved. Each move costs one node of the work
  // budget. Returns true when solved.
  solveLoose(budget) {
    const { W, H, grid } = this;
    const rng = this.rng;
    // Cells forced by propagation (fixed for the whole local search).
    const forced = new Uint8Array(W * H);
    for (let i = 0; i < W * H; i++) if (grid[i] !== UNKNOWN) forced[i] = 1;
    // Column distance: how far column x's run pattern is from its clue.
    // (A count of violated columns gives no gradient — a move that fixes
    // half a column still leaves it "violated". The distance below rewards
    // partial fixes, so descent has a slope to follow.) `or`/`ov` override
    // one cell (row `or`, column x) with value `ov`.
    const colDistance = (x, or = -1, ov = 0) => {
      const clue = this.cols[x];
      let dist = 0;
      let run = 0;
      let bi = 0;
      for (let y = 0; y < H; y++) {
        const cell = y === or ? ov : grid[y * W + x];
        if (cell === FILLED) {
          run++;
        } else if (run > 0) {
          dist += Math.abs(run - (bi < clue.length ? clue[bi] : 0));
          bi++;
          run = 0;
        }
      }
      if (run > 0) {
        dist += Math.abs(run - (bi < clue.length ? clue[bi] : 0));
        bi++;
      }
      for (; bi < clue.length; bi++) dist += clue[bi];
      return dist;
    };
    // Initial full grid: sample each row's placement conditioned on its
    // forced cells.
    for (let y = 0; y < H; y++) {
      const line = grid.slice(y * W, (y + 1) * W);
      const p = this.rowSolvers[y].samplePlacement(line, rng);
      if (!p) return false;
      for (let x = 0; x < W; x++) grid[y * W + x] = p[x] ? FILLED : EMPTY;
    }
    this.unknown = 0; // the grid is now fully assigned (no UNKNOWN cells)
    const colDist = new Int16Array(W);
    const totalDist = () => {
      let t = 0;
      for (let x = 0; x < W; x++) t += colDist[x];
      return t;
    };
    for (let x = 0; x < W; x++) colDist[x] = colDistance(x);
    let cost = totalDist();
    if (cost === 0) return true;
    let bestCost = cost;
    this.looseBest = bestCost;
    this.looseMoves = 0;
    const line = new Int8Array(W);
    const gainF = new Float64Array(W);
    const gainE = new Float64Array(W);
    const order = [];
    for (let y = 0; y < H; y++) order.push(y);
    let stallSweeps = 0;
    let perturbs = 0;
    const resampleRow = (r) => {
      for (let x = 0; x < W; x++) line[x] = forced[r * W + x] ? grid[r * W + x] : UNKNOWN;
      const p = this.rowSolvers[r].samplePlacement(line, rng);
      if (!p) return false;
      for (let x = 0; x < W; x++) grid[r * W + x] = p[x] ? FILLED : EMPTY;
      return true;
    };
    while (budget.nodesLeft > 0) {
      // One sweep: re-optimise every row once, in random order.
      for (let i = order.length - 1; i > 0; i--) {
        const j = (rng() * (i + 1)) | 0;
        const tmp = order[i];
        order[i] = order[j];
        order[j] = tmp;
      }
      let improved = false;
      for (const r of order) {
        if (budget.nodesLeft <= 0) break;
        budget.nodesLeft--;
        this.nodes++;
        this.looseMoves++;
        // Gains of setting each cell of row r to filled / empty.
        for (let x = 0; x < W; x++) {
          const dCur = colDist[x];
          gainF[x] = colDistance(x, r, FILLED) - dCur;
          gainE[x] = colDistance(x, r, EMPTY) - dCur;
        }
        for (let x = 0; x < W; x++) line[x] = forced[r * W + x] ? grid[r * W + x] : UNKNOWN;
        const res = this.rowSolvers[r].bestPlacement(line, gainF, gainE);
        if (!res || res.cost >= 0) continue;
        const changedCols = [];
        for (let x = 0; x < W; x++) {
          const nv = res.placement[x] ? FILLED : EMPTY;
          if (grid[r * W + x] !== nv) {
            grid[r * W + x] = nv;
            changedCols.push(x);
          }
        }
        for (const x of changedCols) colDist[x] = colDistance(x);
        cost = totalDist();
        if (cost < bestCost) {
          bestCost = cost;
          this.looseBest = bestCost;
        }
        improved = true;
        if (cost === 0) return true;
      }
      if (budget.nodesLeft <= 0) break;
      if (improved) {
        stallSweeps = 0;
        perturbs = 0;
        continue;
      }
      stallSweeps++;
      if (stallSweeps < 2) continue;
      stallSweeps = 0;
      perturbs++;
      if (perturbs >= 8) {
        // Full restart from a fresh random row-satisfying grid.
        let ok = true;
        for (let y = 0; y < H; y++) if (!resampleRow(y)) ok = false;
        if (!ok) return false;
        for (let x = 0; x < W; x++) colDist[x] = colDistance(x);
        cost = totalDist();
        if (cost < bestCost) {
          bestCost = cost;
          this.looseBest = bestCost;
        }
        perturbs = 0;
        if (cost === 0) return true;
        continue;
      }
      // Perturbation: resample a few random rows, then descend again.
      for (let k = 0; k < 4; k++) {
        const r = (rng() * H) | 0;
        if (!resampleRow(r)) return false;
      }
      for (let x = 0; x < W; x++) colDist[x] = colDistance(x);
      cost = totalDist();
      if (cost < bestCost) {
        bestCost = cost;
        this.looseBest = bestCost;
      }
      if (cost === 0) return true;
    }
    this.aborted = true;
    return false;
  }
  solve(budget) {
    // Initial propagation first.
    const status = this.propagate();
    if (status === 'solved') return true;
    if (status === 'contra') return false;
    const line = this.chooseBranchLine();
    if (!line) return true;
    // Loose puzzles (thousands of placements per line) defeat DFS
    // branching: local search over row placements instead.
    if (line.count > 64) return this.solveLoose(budget);
    return this.search(budget);
  }

  // The answer grid: unknowns written as '.' so the format is always valid.
  text() {
    const out = [];
    for (let y = 0; y < this.H; y++) {
      let row = '';
      for (let x = 0; x < this.W; x++) {
        row += this.grid[y * this.W + x] === FILLED ? '#' : '.';
      }
      out.push(row);
    }
    return out.join('\n') + '\n';
  }
}

// ---------------------------------------------------------------------------
// Driver: read every instance, solve smallest first, write every answer.
// ---------------------------------------------------------------------------

function parsePuzzle(text) {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0].split(' ').map(Number);
  const clue = (l) => (l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number));
  const rows = lines.slice(1, 1 + height).map(clue);
  const cols = lines.slice(1 + height, 1 + height + width).map(clue);
  return { width, height, rows, cols };
}

function main() {
  const ids = readdirSync(INPUT_DIR).sort();
  const puzzles = ids.map((id) => {
    const parsed = parsePuzzle(readFileSync(join(INPUT_DIR, id, 'puzzle.txt'), 'utf8'));
    return { id, ...parsed, size: parsed.width * parsed.height };
  });
  // Smallest first: if the budget runs out, the easy puzzles are already won.
  puzzles.sort((a, b) => a.size - b.size);
  const budget = { nodesLeft: TOTAL_NODE_BUDGET };
  const results = [];
  for (const p of puzzles) {
    const solver = new Puzzle(p.width, p.height, p.rows, p.cols);
    const initial = Math.min(PER_PUZZLE_NODE_CAP, budget.nodesLeft);
    const perPuzzle = { nodesLeft: initial };
    const solved = solver.solve(perPuzzle);
    budget.nodesLeft -= initial - perPuzzle.nodesLeft;
    mkdirSync(join(OUTPUT_DIR, p.id), { recursive: true });
    writeFileSync(join(OUTPUT_DIR, p.id, 'solution.txt'), solver.text());
    results.push({ id: p.id, solved, nodes: solver.nodes, unknown: solver.unknown, looseBest: solver.looseBest, looseMoves: solver.looseMoves });
  }
  if (process.env.NONO_DEBUG) {
    for (const r of results) {
      process.stderr.write(`${r.id}: ${r.solved ? 'solved' : 'UNSOLVED'} nodes=${r.nodes} unknown=${r.unknown} looseBest=${r.looseBest ?? '-'} looseMoves=${r.looseMoves ?? '-'}\n`);
    }
    process.stderr.write(`budget left: ${budget.nodesLeft}\n`);
  }
}

main();

