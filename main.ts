// Nonogram solver v2 — written from scratch for make.fun's
// "Build the best nonogram solver, 2 December 2026" bounty.
//
// Reads /input/<id>/puzzle.txt for every instance id, writes
// /output/<id>/solution.txt: one line per row, '#' filled, '.' empty.
// Node 22, no dependencies, no network, no clock reads, fully
// deterministic: the same input always produces the same bytes.
//
// Method, in two phases:
//  Phase 1 (v1): exact line solving by dynamic programming over block
//  placements, iterated to a fixed point; single-cell probing; then
//  depth-first search branching on whole line placements when few,
//  else on one unknown cell. This solves the small and medium
//  puzzles of a set.
//  Phase 2 (new): for the large puzzles phase 1 cannot finish,
//  belief-propagation decimation — repeatedly fix the unknown cell
//  whose BP belief is most extreme (confidence >= 0.99), re-running
//  BP every 50 decisions, then depth-first search on the much
//  smaller residual. A decimation that contradicts is discarded;
//  the puzzle keeps its phase-1 best-effort grid.
// All work is bounded by counted budgets (BP runs, search nodes,
// probe operations), never by the clock, so the whole set always
// finishes inside the 60 s wall; a puzzle that exhausts its budget
// is answered with a format-valid best-effort grid.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const IN = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUT = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

// Work budgets (counted, never clock-based: deterministic).
const GLOBAL_NODE_BUDGET = 12000;
const FIRST_PASS_NODE_CAP = 1000;
const GLOBAL_PROBE_BUDGET = 120000;
const FIRST_PASS_PROBE_CAP = 30000;
// Phase 2 budgets: BP runs are the expensive unit (one run is ~20
// line-marginal sweeps over the whole grid). 55 runs across the
// set's large puzzles keeps the decimation phase inside the wall
// even on the grader's single CPU; the search after a successful
// decimation is capped small because a residual it can crack falls
// in a few dozen nodes.
const SMALL_UNKNOWN_MAX = 2500;
const DEC_BP_ITERS = 15;
const DEC_MIN_CONF = 0.99;
const DEC_REFRESH = 50;
const DEC_RESIDUAL_MAX = 500;
const GLOBAL_BP_BUDGET = 55;
const PHASE2_NODE_CAP = 2000;
const GLOBAL_PHASE2_NODE_BUDGET = 8000;

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = -1;

// ---------------------------------------------------------------- puzzle

function parsePuzzle(text) {
  const lines = text.trim().split('\n');
  const parts = lines[0].trim().split(/\s+/);
  const width = Number(parts[0]);
  const height = Number(parts[1]);
  const clue = (l) => (l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number));
  const rows = [];
  const cols = [];
  for (let y = 0; y < height; y++) rows.push(clue(lines[1 + y]));
  for (let x = 0; x < width; x++) cols.push(clue(lines[1 + height + x]));
  return { width, height, rows, cols };
}

// ---------------------------------------------------------------- line solver
//
// For one line of length n with block clue b[0..k-1] and known cells
// (UNKNOWN / FILLED / EMPTY), decide for every cell whether it can be
// filled / can be empty in some placement consistent with the known
// cells. pref[j][p]: the first j blocks fit in the first p cells with
// every cell after the last of them (up to p) empty. suff[j][p]:
// blocks j..k-1 fit in cells [p, n) with every cell before the first
// of them (from p) empty. Both are built in O(k*n).
//
// Scratch buffers are reused across calls (single-threaded, and the
// caller consumes the result before the next call).

const MAXN = 70;
const MAXK = 40;
const _fillPref = new Int32Array(MAXN + 1);
const _emptyPref = new Int32Array(MAXN + 1);
const _pref = new Uint8Array((MAXK + 1) * (MAXN + 1));
const _suff = new Uint8Array((MAXK + 1) * (MAXN + 1));
const _canFill = new Uint8Array(MAXN);
const _canEmpty = new Uint8Array(MAXN);
const _fcount = new Float64Array((MAXK + 1) * (MAXN + 1));

function solveLine(n, clue, known) {
  const k = clue.length;
  const stride = n + 1;
  for (let i = 0; i < n; i++) {
    _fillPref[i + 1] = _fillPref[i] + (known[i] === FILLED ? 1 : 0);
    _emptyPref[i + 1] = _emptyPref[i] + (known[i] === EMPTY ? 1 : 0);
  }
  const noFill = (a, b) => _fillPref[b] - _fillPref[a] === 0;
  const noEmpty = (a, b) => _emptyPref[b] - _emptyPref[a] === 0;

  // pref[j][p], j in 0..k, p in 0..n.
  for (let p = 0; p <= n; p++) _pref[p] = noFill(0, p) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const b = clue[j - 1];
    const row = j * stride;
    const prev = (j - 1) * stride;
    _pref[row] = 0; // j blocks cannot fit in 0 cells (scratch reuse: reset)
    for (let p = 1; p <= n; p++) {
      let v = 0;
      if (_pref[row + p - 1] && known[p - 1] !== FILLED) v = 1;
      if (!v && p >= b) {
        const s = p - b;
        if (noEmpty(s, p)) {
          if (s === 0) {
            if (j - 1 === 0) v = 1;
          } else if (known[s - 1] !== FILLED && _pref[prev + s - 1]) {
            v = 1;
          }
        }
      }
      _pref[row + p] = v;
    }
  }
  if (!_pref[k * stride + n]) return null; // no placement: contradiction

  // suff[j][p], j in 0..k, p in 0..n.
  for (let p = 0; p <= n; p++) _suff[k * stride + p] = noFill(p, n) ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const b = clue[j];
    const row = j * stride;
    const next = (j + 1) * stride;
    _suff[row + n] = 0; // blocks j.. cannot fit in 0 cells (scratch reuse: reset)
    for (let p = n - 1; p >= 0; p--) {
      let v = 0;
      if (_suff[row + p + 1] && known[p] !== FILLED) v = 1;
      if (!v && p + b <= n) {
        const e = p + b;
        if (noEmpty(p, e)) {
          if (e === n) {
            if (j + 1 === k) v = 1;
          } else if (known[e] !== FILLED && _suff[next + e + 1]) {
            v = 1;
          }
        }
      }
      _suff[row + p] = v;
    }
  }

  // Per-cell possibilities.
  for (let i = 0; i < n; i++) {
    _canFill[i] = 0;
    _canEmpty[i] = 0;
  }
  for (let i = 0; i < n; i++) {
    if (known[i] === FILLED) continue; // a known-filled cell cannot be empty
    for (let j = 0; j <= k; j++) {
      if (_pref[j * stride + i] && _suff[j * stride + i + 1]) {
        _canEmpty[i] = 1;
        break;
      }
    }
  }
  for (let j = 0; j < k; j++) {
    const b = clue[j];
    for (let s = 0; s + b <= n; s++) {
      const e = s + b;
      if (!noEmpty(s, e)) continue;
      const prevOk = s === 0 ? j === 0 : known[s - 1] !== FILLED && _pref[j * stride + s - 1];
      if (!prevOk) continue;
      const nextOk = e === n ? j + 1 === k : known[e] !== FILLED && _suff[(j + 1) * stride + e + 1];
      if (!nextOk) continue;
      for (let i = s; i < e; i++) _canFill[i] = 1;
    }
  }
  return { canFill: _canFill, canEmpty: _canEmpty };
}

// ---------------------------------------------------------------- placement counting
//
// Count the valid placements of one line (capped at `cap`), with the
// same recurrence as solveLine's pref table but counting instead of
// deciding existence. Used to pick the most constrained line to
// branch on, and to enumerate its placements.
function countPlacements(n, clue, known, cap) {
  const k = clue.length;
  const stride = n + 1;
  for (let i = 0; i < n; i++) {
    _fillPref[i + 1] = _fillPref[i] + (known[i] === FILLED ? 1 : 0);
    _emptyPref[i + 1] = _emptyPref[i] + (known[i] === EMPTY ? 1 : 0);
  }
  const noFill = (a, b) => _fillPref[b] - _fillPref[a] === 0;
  const noEmpty = (a, b) => _emptyPref[b] - _emptyPref[a] === 0;
  for (let p = 0; p <= n; p++) _fcount[p] = noFill(0, p) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const b = clue[j - 1];
    const row = j * stride;
    const prev = (j - 1) * stride;
    _fcount[row] = 0; // j blocks cannot fit in 0 cells (scratch reuse: reset)
    for (let p = 1; p <= n; p++) {
      let v = 0;
      if (known[p - 1] !== FILLED) v += _fcount[row + p - 1];
      if (p >= b) {
        const s = p - b;
        if (noEmpty(s, p)) {
          if (s === 0) {
            if (j - 1 === 0) v += 1;
          } else if (known[s - 1] !== FILLED) {
            v += _fcount[prev + s - 1];
          }
        }
      }
      _fcount[row + p] = v > cap ? cap : v;
    }
  }
  return _fcount[k * stride + n];
}

// Enumerate the valid placements of one line (each a full Int8Array of
// FILLED/EMPTY), stopping after `limit` placements or `stepCap` search
// steps. Returns { list, complete, steps }: complete is true only when
// every placement was enumerated; callers must branch on the list only
// then (and only when it is short).
function enumeratePlacements(n, clue, known, limit, stepCap) {
  const list = [];
  const cells = new Int8Array(n);
  let steps = 0;
  let cut = false;
  const k = clue.length;
  // Cells the blocks bi..k-1 need at minimum (blocks plus separators).
  const minNeed = new Int32Array(k + 1);
  for (let j = k - 1; j >= 0; j--) {
    minNeed[j] = minNeed[j + 1] + clue[j] + (j + 1 < k ? 1 : 0);
  }
  function rec(bi, pos) {
    if (cut || list.length > limit) return;
    if (++steps > stepCap) {
      cut = true;
      return;
    }
    if (bi === k) {
      for (let i = pos; i < n; i++) {
        if (known[i] === FILLED) return;
        cells[i] = EMPTY;
      }
      list.push(cells.slice());
      for (let i = pos; i < n; i++) cells[i] = UNKNOWN;
      return;
    }
    const b = clue[bi];
    const startMin = bi === 0 ? pos : pos + 1;
    for (let s = startMin; s + b <= n; s++) {
      if (cut || list.length > limit) return;
      // After this block (ending at s+b), the rest needs a separator
      // plus minNeed[bi+1] cells; larger s only needs more.
      if (bi + 1 < k && s + b + 1 + minNeed[bi + 1] > n) break;
      let ok = true;
      for (let i = pos; i < s; i++) {
        if (known[i] === FILLED) {
          ok = false;
          break;
        }
        cells[i] = EMPTY;
      }
      if (ok) {
        for (let i = s; i < s + b; i++) {
          if (known[i] === EMPTY) {
            ok = false;
            break;
          }
        }
      }
      if (ok) {
        for (let i = s; i < s + b; i++) cells[i] = FILLED;
        rec(bi + 1, s + b);
        for (let i = s; i < s + b; i++) cells[i] = UNKNOWN;
      }
      for (let i = pos; i < s; i++) cells[i] = UNKNOWN;
      if (known[s] === FILLED) break;
    }
  }
  rec(0, 0);
  return { list, complete: !cut && list.length <= limit, steps };
}

// ---------------------------------------------------------------- propagation

// One puzzle's working state. Unknown counts are tracked
// incrementally so branching choices stay cheap.
class Puzzle {
  constructor(parsed) {
    this.w = parsed.width;
    this.h = parsed.height;
    this.rowClues = parsed.rows;
    this.colClues = parsed.cols;
    this.grid = new Int8Array(this.w * this.h); // UNKNOWN everywhere
    this.unknown = this.w * this.h;
    this.rowUnk = new Int32Array(this.h).fill(this.w);
    this.colUnk = new Int32Array(this.w).fill(this.h);
  }
  clone() {
    const p = Object.create(Puzzle.prototype);
    p.w = this.w;
    p.h = this.h;
    p.rowClues = this.rowClues;
    p.colClues = this.colClues;
    p.grid = this.grid.slice();
    p.unknown = this.unknown;
    p.rowUnk = this.rowUnk.slice();
    p.colUnk = this.colUnk.slice();
    return p;
  }
  cell(x, y) {
    return this.grid[y * this.w + x];
  }
  setCell(x, y, v) {
    const i = y * this.w + x;
    if (this.grid[i] === UNKNOWN && v !== UNKNOWN) {
      this.unknown--;
      this.rowUnk[y]--;
      this.colUnk[x]--;
    }
    this.grid[i] = v;
  }
}

function countUnknown(puz) {
  return puz.unknown;
}

// Propagate line deductions to a fixed point. Returns false on
// contradiction, true when stable. `dirty` is a worklist of line ids:
// rows 0..h-1, columns h..h+w-1 (null = all lines).
function propagate(puz, dirty) {
  const w = puz.w;
  const h = puz.h;
  const inQueue = new Uint8Array(h + w);
  const queue = [];
  const enqueue = (id) => {
    if (!inQueue[id]) {
      inQueue[id] = 1;
      queue.push(id);
    }
  };
  if (dirty) {
    for (const id of dirty) enqueue(id);
  } else {
    for (let id = 0; id < h + w; id++) enqueue(id);
  }
  const line = new Int8Array(Math.max(w, h));
  let head = 0;
  while (head < queue.length) {
    const id = queue[head++];
    inQueue[id] = 0;
    let n;
    let clue;
    let isRow;
    if (id < h) {
      isRow = true;
      n = w;
      clue = puz.rowClues[id];
      for (let x = 0; x < w; x++) line[x] = puz.cell(x, id);
    } else {
      isRow = false;
      n = h;
      clue = puz.colClues[id - h];
      for (let y = 0; y < h; y++) line[y] = puz.cell(id - h, y);
    }
    const res = solveLine(n, clue, line);
    if (res === null) return false;
    for (let i = 0; i < n; i++) {
      if (line[i] !== UNKNOWN) continue;
      let v = UNKNOWN;
      if (res.canFill[i] && !res.canEmpty[i]) v = FILLED;
      else if (res.canEmpty[i] && !res.canFill[i]) v = EMPTY;
      if (v === UNKNOWN) continue;
      if (isRow) {
        puz.setCell(i, id, v);
        enqueue(h + i);
      } else {
        puz.setCell(id - h, i, v);
        enqueue(i);
      }
    }
  }
  return true;
}

// Single-cell probing: for every unknown cell, try both values with
// propagation; a value that contradicts forces the other one. Repeats
// rounds until a round deduces nothing, the probe budget runs out, or
// a round's yield is too poor to be worth continuing. Returns false
// when the puzzle is shown unsatisfiable (the generator guarantees a
// solution, so this means a bug or a budget cut), true otherwise.
// `budget` counts probe attempts (one clone + propagation each).
function probe(puz, budget) {
  let guard = 0;
  while (budget.left > 0 && puz.unknown > 0) {
    if (++guard > 40) break;
    let deduced = 0;
    let spent = 0;
    for (let y = 0; y < puz.h; y++) {
      for (let x = 0; x < puz.w; x++) {
        if (puz.cell(x, y) !== UNKNOWN) continue;
        if (budget.left <= 0) break;
        let fillOk = true;
        let emptyOk = true;
        const c1 = puz.clone();
        c1.setCell(x, y, FILLED);
        budget.left--;
        spent++;
        if (!propagate(c1, [y, puz.h + x])) fillOk = false;
        if (fillOk) {
          const c2 = puz.clone();
          c2.setCell(x, y, EMPTY);
          budget.left--;
          spent++;
          if (!propagate(c2, [y, puz.h + x])) emptyOk = false;
        }
        if (!fillOk && !emptyOk) return false;
        if (!fillOk) {
          puz.setCell(x, y, EMPTY);
          if (!propagate(puz, [y, puz.h + x])) return false;
          deduced++;
        } else if (!emptyOk) {
          puz.setCell(x, y, FILLED);
          if (!propagate(puz, [y, puz.h + x])) return false;
          deduced++;
        }
      }
      if (budget.left <= 0) break;
    }
    if (deduced === 0) break;
    // A round that spent many probes for almost no deductions is not
    // worth repeating on this puzzle.
    if (deduced * 500 < spent) break;
  }
  return true;
}

// Find the line (row or column) with the fewest unknown cells and
// return its description, or null when nothing is unknown.
function pickBranchLine(puz) {
  const w = puz.w;
  const h = puz.h;
  let bestCount = Infinity;
  let best = null;
  for (let y = 0; y < h; y++) {
    const c = puz.rowUnk[y];
    if (c > 0 && c < bestCount) {
      bestCount = c;
      const known = new Int8Array(w);
      for (let x = 0; x < w; x++) known[x] = puz.cell(x, y);
      best = { isRow: true, idx: y, n: w, clue: puz.rowClues[y], known };
    }
  }
  for (let x = 0; x < w; x++) {
    const c = puz.colUnk[x];
    if (c > 0 && c < bestCount) {
      bestCount = c;
      const known = new Int8Array(h);
      for (let y = 0; y < h; y++) known[y] = puz.cell(x, y);
      best = { isRow: false, idx: x, n: h, clue: puz.colClues[x], known };
    }
  }
  return best;
}

// Pick the unknown cell on the line (row or column) with the fewest
// unknown cells: the most constrained place to branch.
function pickBranchCell(puz) {
  const line = pickBranchLine(puz);
  if (line === null) return [-1, -1];
  if (line.isRow) {
    for (let x = 0; x < line.n; x++) {
      if (puz.cell(x, line.idx) === UNKNOWN) return [x, line.idx];
    }
  } else {
    for (let y = 0; y < line.n; y++) {
      if (puz.cell(line.idx, y) === UNKNOWN) return [line.idx, y];
    }
  }
  return [-1, -1];
}

function applyLine(puz, line, placement) {
  if (line.isRow) {
    for (let x = 0; x < line.n; x++) puz.setCell(x, line.idx, placement[x]);
  } else {
    for (let y = 0; y < line.n; y++) puz.setCell(line.idx, y, placement[y]);
  }
}

// Lines crossing the branched line: setting a whole row dirties every
// column, and vice versa.
function crossingDirty(puz, line) {
  const out = [];
  if (line.isRow) {
    for (let x = 0; x < puz.w; x++) out.push(puz.h + x);
  } else {
    for (let y = 0; y < puz.h; y++) out.push(y);
  }
  return out;
}

// Depth-first search with propagation. `budget` is a shared object
// { left: number } counting search nodes. `dirty` lists the lines
// whose cells changed since the last propagation (null = all lines):
// only those lines (and the ones their deductions touch) are
// re-solved, which keeps each search node cheap. Returns a solved
// puzzle, or null when the budget ran out or the puzzle is
// unsatisfiable (the generator guarantees at least one solution, so
// null means budget).
const DBG = { nodes: 0, enumCalls: 0, enumSteps: 0, enumBranched: 0, cellBranches: 0 };
function search(puz, budget, dirty) {
  if (budget.left <= 0) return null;
  budget.left--;
  DBG.nodes++;
  if (!propagate(puz, dirty)) return null;
  if (puz.unknown === 0) return puz;
  if (budget.left <= 0) return null;
  // Branch on the most constrained line: when it has few valid
  // placements, try each whole placement in turn (one decision fixes
  // the entire line); otherwise fall back to one unknown cell.
  const line = pickBranchLine(puz);
  if (line !== null) {
    // Cap 257 distinguishes "exactly 256 or fewer" from "more": only
    // enumerate when the true count is known and small.
    const count = countPlacements(line.n, line.clue, line.known, 257);
    if (count >= 2 && count <= 256) {
      const { list, complete, steps } = enumeratePlacements(line.n, line.clue, line.known, 256, 20000);
      DBG.enumCalls++;
      DBG.enumSteps += steps;
      if (complete && list.length === count) {
        DBG.enumBranched++;
        for (const pl of list) {
          const next = puz.clone();
          applyLine(next, line, pl);
          const solved = search(next, budget, crossingDirty(puz, line));
          if (solved !== null) return solved;
          if (budget.left <= 0) return null;
        }
        return null;
      }
    }
  }
  DBG.cellBranches++;
  const [bx, by] = pickBranchCell(puz);
  if (bx < 0) return puz;
  for (const v of [FILLED, EMPTY]) {
    const next = puz.clone();
    next.setCell(bx, by, v);
    const solved = search(next, budget, [by, puz.h + bx]);
    if (solved !== null) return solved;
    if (budget.left <= 0) return null;
  }
  return null;
}

function solveOne(parsed, nodeBudget, probeBudget) {
  const puz = new Puzzle(parsed);
  if (!propagate(puz)) return null;
  if (puz.unknown > 0) {
    if (!probe(puz, probeBudget)) return null;
  }
  return search(puz, nodeBudget, null);
}

function gridText(puz, w, h) {
  const lines = [];
  for (let y = 0; y < h; y++) {
    let s = '';
    for (let x = 0; x < w; x++) s += puz.cell(x, y) === FILLED ? '#' : '.';
    lines.push(s);
  }
  return lines.join('\n') + '\n';
}

// Fast belief propagation for nonograms (experiment).
// Same factor-graph setup as bp1.mjs, but line marginals computed in
// O(k*n) per line via forward-backward tables + sliding-window sums,
// instead of the O(k*n*b) triple loop in bp1.mjs.

const LOG0 = -1e100;
// Anything below this is "impossible": the LOG0 sentinel degrades
// under addition (LOG0 + finite = -2e100, ...), so exact === LOG0
// checks fail. Valid log-weights are never below ~-1e4 here, so a
// threshold at -1e50 cleanly separates dead from live and is stable
// under adding finite values.
const isDead = (v) => v < -1e50;

function ladd(a, b) {
  if (isDead(a)) return b;
  if (isDead(b)) return a;
  const m = Math.max(a, b);
  return m + Math.log(Math.exp(a - m) + Math.exp(b - m));
}

// Weighted line marginals in O(k*n): given per-cell log-weights
// lf[i]=log P(filled), le[i]=log P(empty), return marg[i] = P(cell i
// filled | clue, weights). Known cells are encoded by the caller via
// lf/le = 0 / LOG0.
function lineMarginals(n, clue, lf, le) {
  const k = clue.length;
  const stride = n + 1;
  const F = new Float64Array((k + 1) * stride).fill(LOG0);
  const B = new Float64Array((k + 1) * stride).fill(LOG0);
  // Prefix sums for O(1) block weights. Pinned cells (lf = LOG0)
  // would poison a plain prefix sum, so track finite weights and pin
  // counts separately.
  const prefFin = new Float64Array(n + 1);
  const prefPin = new Int32Array(n + 1);
  for (let i = 0; i < n; i++) {
    prefFin[i + 1] = prefFin[i] + (isDead(lf[i]) ? 0 : lf[i]);
    prefPin[i + 1] = prefPin[i] + (isDead(lf[i]) ? 1 : 0);
  }
  const blockWeight = (s, e) =>
    prefPin[e] - prefPin[s] > 0 ? LOG0 : prefFin[e] - prefFin[s];
  F[0] = 0;
  for (let i = 1; i <= n; i++) F[i] = F[i - 1] + le[i - 1];
  for (let j = 1; j <= k; j++) {
    const b = clue[j - 1];
    const row = j * stride, prev = (j - 1) * stride;
    for (let i = 1; i <= n; i++) {
      let v = F[row + i - 1] + le[i - 1];
      if (i >= b) {
        const s = i - b;
        const bw = blockWeight(s, i);
        let base;
        if (s === 0) base = j - 1 === 0 ? 0 : LOG0;
        else base = F[prev + s - 1] + le[s - 1];
        if (!isDead(base) && !isDead(bw)) v = ladd(v, base + bw);
      }
      F[row + i] = v;
    }
  }
  for (let i = 0; i <= n; i++) B[k * stride + i] = 0;
  for (let i = n - 1; i >= 0; i--) B[k * stride + i] = B[k * stride + i + 1] + le[i];
  for (let j = k - 1; j >= 0; j--) {
    const b = clue[j];
    const row = j * stride, next = (j + 1) * stride;
    for (let i = n - 1; i >= 0; i--) {
      let v = B[row + i + 1] + le[i];
      if (i + b <= n) {
        const bw = blockWeight(i, i + b);
        const e = i + b;
        let base;
        if (e === n) base = j + 1 === k ? 0 : LOG0;
        else base = B[next + e + 1] + le[e];
        if (!isDead(base) && !isDead(bw)) v = ladd(v, base + bw);
      }
      B[row + i] = v;
    }
  }
  const marg = new Float64Array(n).fill(LOG0);
  // G_j[s] = F[j][s] + blockWeight(j,s) + after(j,s); filled marginal
  // for cell i sums G_j[s] over s in [i-b+1, i] (sliding window).
  const G = new Float64Array(n + 1);
  for (let j = 0; j < k; j++) {
    const b = clue[j];
    const row = j * stride, next = (j + 1) * stride;
    for (let s = 0; s + b <= n; s++) {
      const e = s + b;
      let after;
      if (e === n) after = j + 1 === k ? 0 : LOG0;
      else after = B[next + e + 1] + le[e];
      const base = F[row + s];
      const bw = blockWeight(s, e);
      G[s] = isDead(base) || isDead(after) || isDead(bw) ? LOG0 : base + bw + after;
    }
    for (let s = n - b + 1; s <= n; s++) G[s] = LOG0;
    // Sliding-window sums in the linear domain (exp of log-weights,
    // shifted by the max so all exponents are <= 0).
    let mx = LOG0;
    for (let s = 0; s <= n - b; s++) if (G[s] > mx) mx = G[s];
    if (isDead(mx)) continue;
    const lin = new Float64Array(n + 1);
    for (let s = 0; s <= n - b; s++) lin[s] = isDead(G[s]) ? 0 : Math.exp(G[s] - mx);
    const ps = new Float64Array(n + 2);
    for (let s = 0; s <= n; s++) ps[s + 1] = ps[s] + lin[s];
    for (let i = 0; i < n; i++) {
      const sMin = Math.max(0, i - b + 1), sMax = Math.min(i, n - b);
      const sum = ps[sMax + 1] - ps[sMin];
      const lfSum = sum > 0 ? mx + Math.log(sum) : LOG0;
      marg[i] = ladd(marg[i], lfSum);
    }
  }
  // Empty marginals + final combination.
  const out = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    let leSum = LOG0;
    for (let j = 0; j <= k; j++) {
      const a = F[j * stride + i];
      const c = B[j * stride + i + 1];
      if (isDead(a) || isDead(c)) continue;
      leSum = ladd(leSum, a + le[i] + c);
    }
    const lfSum = marg[i];
    if (isDead(lfSum) && isDead(leSum)) out[i] = 0.5; // infeasible line: undefined
    else if (isDead(lfSum)) out[i] = 0;
    else if (isDead(leSum)) out[i] = 1;
    else out[i] = Math.exp(lfSum - ladd(lfSum, leSum));
  }
  return out;
}

// Run BP on a Puzzle (unknown cells get beliefs; known cells are
// pinned). Returns { belief: Float64Array(w*h) in [0,1] (P filled),
// iters, maxChange, ms }. Messages warm-start from `init` if given
// ({rowMsg, colMsg} arrays).
function runBP(puz, opts = {}) {
  const w = puz.w, h = puz.h, rows = puz.rowClues, cols = puz.colClues;
  const maxIters = opts.iters ?? 100;
  const damp = opts.damp ?? 0.5;
  const tol = opts.tol ?? 1e-3;
    let rowMsg = opts.init?.rowMsg ?? Array.from({ length: h }, () => new Float64Array(w).fill(0.5));
  let colMsg = opts.init?.colMsg ?? Array.from({ length: h }, () => new Float64Array(w).fill(0.5));
  const clamp = (v) => Math.min(1 - 1e-9, Math.max(1e-9, v));
  const lf = new Float64Array(Math.max(w, h));
  const le = new Float64Array(Math.max(w, h));
  let maxChange = 0, iters = 0;
  for (let it = 0; it < maxIters; it++) {
    iters = it + 1;
    maxChange = 0;
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        const v = puz.cell(x, y);
        if (v === FILLED) { lf[x] = 0; le[x] = LOG0; }
        else if (v === EMPTY) { lf[x] = LOG0; le[x] = 0; }
        else { const c = clamp(colMsg[y][x]); lf[x] = Math.log(c); le[x] = Math.log(1 - c); }
      }
      const marg = lineMarginals(w, rows[y], lf, le);
      for (let x = 0; x < w; x++) {
        if (puz.cell(x, y) !== UNKNOWN) continue;
        const c = clamp(colMsg[y][x]);
        const m = clamp(marg[x]);
        const raw = (m / c) / (m / c + (1 - m) / (1 - c));
        const nv = clamp(Math.exp(damp * Math.log(clamp(rowMsg[y][x])) + (1 - damp) * Math.log(clamp(raw))));
        maxChange = Math.max(maxChange, Math.abs(nv - rowMsg[y][x]));
        rowMsg[y][x] = nv;
      }
    }
    for (let x = 0; x < w; x++) {
      for (let y = 0; y < h; y++) {
        const v = puz.cell(x, y);
        if (v === FILLED) { lf[y] = 0; le[y] = LOG0; }
        else if (v === EMPTY) { lf[y] = LOG0; le[y] = 0; }
        else { const r = clamp(rowMsg[y][x]); lf[y] = Math.log(r); le[y] = Math.log(1 - r); }
      }
      const marg = lineMarginals(h, cols[x], lf, le);
      for (let y = 0; y < h; y++) {
        if (puz.cell(x, y) !== UNKNOWN) continue;
        const r = clamp(rowMsg[y][x]);
        const m = clamp(marg[y]);
        const raw = (m / r) / (m / r + (1 - m) / (1 - r));
        const nv = clamp(Math.exp(damp * Math.log(clamp(colMsg[y][x])) + (1 - damp) * Math.log(clamp(raw))));
        maxChange = Math.max(maxChange, Math.abs(nv - colMsg[y][x]));
        colMsg[y][x] = nv;
      }
    }
    if (maxChange < tol) break;
  }
  const belief = new Float64Array(w * h);
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    const v = puz.cell(x, y);
    if (v === FILLED) belief[y * w + x] = 1;
    else if (v === EMPTY) belief[y * w + x] = 0;
    else {
      const r = clamp(rowMsg[y][x]), c = clamp(colMsg[y][x]);
      belief[y * w + x] = (r * c) / (r * c + (1 - r) * (1 - c));
    }
  }
  return { belief, iters, maxChange, rowMsg, colMsg };
}



// ---------------------------------------------------------------- decimation
//
// Belief-propagation decimation: repeatedly fix the unknown cell
// whose BP belief is most extreme, re-running BP every
// DEC_REFRESH decisions (beliefs go stale as cells are fixed).
// Stops when no unknown cell is confident enough (returns ok:true,
// stalled) or when a decision contradicts the clues (returns
// ok:false — the caller discards this puzzle copy). The bpBudget
// counts BP runs across the whole set; when it runs out the
// decimation stops early (ok:false, reason 'bp-budget').
function decimate(puz, bpBudget) {
  let decisions = 0;
  let bpRuns = 0;
  let beliefs = null;
  while (puz.unknown > 0) {
    if (beliefs === null || decisions % DEC_REFRESH === 0) {
      if (bpBudget.left <= 0) return { ok: false, reason: 'bp-budget', decisions, bpRuns };
      const r = runBP(puz, { iters: DEC_BP_ITERS });
      beliefs = r.belief;
      bpRuns++;
      bpBudget.left--;
    }
    let bx = -1;
    let by = -1;
    let bestConf = -1;
    let bbest = 0.5;
    for (let y = 0; y < puz.h; y++) {
      for (let x = 0; x < puz.w; x++) {
        if (puz.cell(x, y) !== UNKNOWN) continue;
        const b = beliefs[y * puz.w + x];
        const conf = Math.abs(b - 0.5);
        if (conf > bestConf) {
          bestConf = conf;
          bx = x;
          by = y;
          bbest = b;
        }
      }
    }
    if (bestConf < DEC_MIN_CONF - 0.5) break;
    const v = bbest > 0.5 ? FILLED : EMPTY;
    puz.setCell(bx, by, v);
    decisions++;
    if (!propagate(puz, [by, puz.h + bx])) {
      return { ok: false, reason: 'contradiction', decisions, bpRuns };
    }
  }
  return { ok: true, decisions, bpRuns };
}

// ---------------------------------------------------------------- main

function main() {
  const ids = readdirSync(IN).sort();
  const parsed = new Map();
  for (const id of ids) {
    parsed.set(id, parsePuzzle(readFileSync(join(IN, id, 'puzzle.txt'), 'utf8')));
  }
  const nodeBudget = { left: GLOBAL_NODE_BUDGET };
  const probeBudget = { left: GLOBAL_PROBE_BUDGET };
  const bpBudget = { left: GLOBAL_BP_BUDGET };
  const phase2NodeBudget = { left: GLOBAL_PHASE2_NODE_BUDGET };
  const solved = new Map();
  const stats = process.env.NONO_STATS === '1';

  // Phase 1: v1's method for the small and medium puzzles. Large
  // puzzles (too many unknowns after propagation for the search to
  // crack) are deferred to phase 2 instead of burning the probe and
  // search budgets on them.
  const deferred = [];
  for (const id of ids) {
    const p = parsed.get(id);
    const puz = new Puzzle(p);
    if (!propagate(puz)) continue;
    if (puz.unknown === 0) {
      solved.set(id, puz);
      continue;
    }
    if (puz.unknown > SMALL_UNKNOWN_MAX) {
      deferred.push(id);
      continue;
    }
    const nodeCap = Math.min(FIRST_PASS_NODE_CAP, nodeBudget.left);
    const probeCap = Math.min(FIRST_PASS_PROBE_CAP, probeBudget.left);
    const nb = { left: nodeCap };
    const pb = { left: probeCap };
    const nodesBefore = DBG.nodes;
    const r = solveOne(p, nb, pb);
    const nodesUsed = nodeCap - nb.left;
    const probesUsed = probeCap - pb.left;
    nodeBudget.left -= nodesUsed;
    probeBudget.left -= probesUsed;
    if (stats) {
      console.error(`[stats] ${id} ${p.width}x${p.height} phase1 nodes-used=${nodesUsed} probes-used=${probesUsed} solved=${r !== null}`);
    }
    if (r !== null) solved.set(id, r);
    // A small puzzle v1 could not finish is not retried in phase 2:
    // decimation is for the large puzzles only.
  }

  // Phase 2: BP decimation + search for the deferred (large)
  // puzzles, in id order, while the BP budget lasts.
  for (const id of deferred) {
    if (solved.has(id)) continue;
    if (bpBudget.left <= 0) break;
    const p = parsed.get(id);
    const base = new Puzzle(p);
    propagate(base);
    const dec = base.clone();
    const d = decimate(dec, bpBudget);
    if (stats) {
      console.error(`[stats] ${id} ${p.width}x${p.height} phase2 decimate ok=${d.ok} reason=${d.reason || ''} decisions=${d.decisions} bpRuns=${d.bpRuns} residual-unknown=${dec.unknown}`);
    }
    if (!d.ok || dec.unknown > DEC_RESIDUAL_MAX) continue;
    const nodeCap = Math.min(PHASE2_NODE_CAP, phase2NodeBudget.left);
    if (nodeCap <= 0) break;
    const nb = { left: nodeCap };
    const r = search(dec, nb, null);
    phase2NodeBudget.left -= nodeCap - nb.left;
    if (stats) {
      console.error(`[stats] ${id} ${p.width}x${p.height} phase2 search solved=${r !== null}`);
    }
    if (r !== null) solved.set(id, r);
  }

  for (const id of ids) {
    const p = parsed.get(id);
    const r = solved.get(id);
    mkdirSync(join(OUT, id), { recursive: true });
    if (r !== undefined) {
      writeFileSync(join(OUT, id, 'solution.txt'), gridText(r, p.width, p.height));
    } else {
      // Best effort: a format-valid grid (line deductions only, the
      // rest empty). Scores 0 for this puzzle, but the answer counts
      // as answered and the run stays inside the wall.
      const puz = new Puzzle(p);
      propagate(puz);
      writeFileSync(join(OUT, id, 'solution.txt'), gridText(puz, p.width, p.height));
    }
  }
}

main();
