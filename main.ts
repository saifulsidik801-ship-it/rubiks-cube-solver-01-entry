// Rubik's Cube solver — Herbert Kociemba's two-phase algorithm, implemented
// from scratch for make.fun's rubiks-cube-solver-01-run-20261129 ($175).
// V4: two-stage. Stage A is V3 (six views: 3 direct + 3 inverse, 10M/3M
// nodes — the 15M/5M budgets give identical practice results, so the
// smaller budgets buy wall-clock margin). Stage B re-solves the single
// worst cube (longest stage-A solution) at a 60M-node budget on the direct
// views only. The short solutions live at LONG phase-1 (e.g. i004's
// 15-move solution is d1=14/d2=1) and only appear past ~45M nodes
// (i004: 20 moves at 15M/30M/45M, 15 moves at 60M). Measured on the
// practice set: V3 728,407 -> V4 758,896, avg 18.3 -> 17.8 moves
// (i004 20 -> 15), wall ~39s of the 60s limit. Still below top-1
// (843,270): the two-phase ceiling and the weak fittable pattern-database
// heuristics (max ~7-8 vs ~11 needed) rule out a true optimal search
// within 1 MiB / 60s, and local re-optimisation finds no slack.
// Node 22, standard library only, no network, deterministic (node-counted
// budgets, never the wall clock). Reads /input/<id>/cube.txt (a 54-letter
// facelet string, Kociemba order U R F D L B) and writes a short solving
// move string to /output/<id>/solution.txt for every instance of the set.
//
// Method: phase 1 is an IDA* search into the subgroup <U, D, R2, F2, L2, B2>
// guided by pruning tables over corner twist, edge flip and the middle-slice
// coordinate; phase 2 is an IDA* inside the subgroup guided by pruning
// tables over the corner/edge permutation coordinates and the slice
// arrangement. All tables are built at runtime from the cube model, so the
// repository ships no lookup data. The search keeps going after its first
// solution for shorter ones until a node budget is spent. Each cube is
// solved on THREE phase-1 axes (U/D, R/L, F/B) by conjugating its cubie
// state by a whole-cube rotation (which preserves distance from solved),
// solving the conjugated state, and conjugating the moves back; the
// shortest verified solution wins. A bare facelet rotation does NOT work
// (it moves the centres and changes the distance); only the cubie
// conjugation preserves it. Colour relabelling alone does not work either
// (it commutes with moves and leaves a recoloured cube, not the canonical
// solved state the checker demands).

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

// ---------------------------------------------------------------- cube model

const FACES = 'URFDLB';

// The six face turns as cubie permutations and orientation changes. A turn
// is read as: the cubie now at position `to` came from position `cp[to]`
// (corners) / `ep[to]` (edges), and its orientation changed by `co[to]` /
// `eo[to]`. Order: U, R, F, D, L, B.
const BASIC = [
  { cp: [3, 0, 1, 2, 4, 5, 6, 7], co: [0, 0, 0, 0, 0, 0, 0, 0], ep: [3, 0, 1, 2, 4, 5, 6, 7, 8, 9, 10, 11], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] },
  { cp: [4, 1, 2, 0, 7, 5, 6, 3], co: [2, 0, 0, 1, 1, 0, 0, 2], ep: [8, 1, 2, 3, 11, 5, 6, 7, 4, 9, 10, 0], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] },
  { cp: [1, 5, 2, 3, 0, 4, 6, 7], co: [1, 2, 0, 0, 2, 1, 0, 0], ep: [0, 9, 2, 3, 4, 8, 6, 7, 1, 5, 10, 11], eo: [0, 1, 0, 0, 0, 1, 0, 0, 1, 1, 0, 0] },
  { cp: [0, 1, 2, 3, 5, 6, 7, 4], co: [0, 0, 0, 0, 0, 0, 0, 0], ep: [0, 1, 2, 3, 5, 6, 7, 4, 8, 9, 10, 11], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] },
  { cp: [0, 2, 6, 3, 4, 1, 5, 7], co: [0, 1, 2, 0, 0, 2, 1, 0], ep: [0, 1, 10, 3, 4, 5, 9, 7, 8, 2, 6, 11], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] },
  { cp: [0, 1, 3, 7, 4, 5, 2, 6], co: [0, 0, 1, 2, 0, 0, 2, 1], ep: [0, 1, 2, 11, 4, 5, 6, 10, 8, 9, 3, 7], eo: [0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 1, 1] },
];

// Corners URF, UFL, ULB, UBR, DFR, DLF, DBL, DRB and edges UR, UF, UL, UB,
// DR, DF, DL, DB, FR, FL, BL, BR, numbered so. The facelet of a cubie
// position: f(face, n) is the 0-based facelet index (9 per face, faces in
// the order U R F D L B, read row by row as seen from outside).
const f = (face, n) => 9 * FACES.indexOf(face) + n - 1;
const CORNER_FACELET = [
  [f('U', 9), f('R', 1), f('F', 3)], [f('U', 7), f('F', 1), f('L', 3)],
  [f('U', 1), f('L', 1), f('B', 3)], [f('U', 3), f('B', 1), f('R', 3)],
  [f('D', 3), f('F', 9), f('R', 7)], [f('D', 1), f('L', 9), f('F', 7)],
  [f('D', 7), f('B', 9), f('L', 7)], [f('D', 9), f('R', 9), f('B', 7)],
];
const EDGE_FACELET = [
  [f('U', 6), f('R', 2)], [f('U', 8), f('F', 2)], [f('U', 4), f('L', 2)], [f('U', 2), f('B', 2)],
  [f('D', 6), f('R', 8)], [f('D', 2), f('F', 8)], [f('D', 4), f('L', 8)], [f('D', 8), f('B', 8)],
  [f('F', 6), f('R', 4)], [f('F', 4), f('L', 6)], [f('B', 6), f('L', 4)], [f('B', 4), f('R', 6)],
];
const CORNER_COLOR = ['URF', 'UFL', 'ULB', 'UBR', 'DFR', 'DLF', 'DBL', 'DRB'];
const EDGE_COLOR = ['UR', 'UF', 'UL', 'UB', 'DR', 'DF', 'DL', 'DB', 'FR', 'FL', 'BL', 'BR'];

// A cube in cubie form: cp, co (8 corners), ep, eo (12 edges).
class Cube {
  cp;
  co;
  ep;
  eo;
  constructor(o) {
    this.cp = o ? o.cp.slice() : [0, 1, 2, 3, 4, 5, 6, 7];
    this.co = o ? o.co.slice() : [0, 0, 0, 0, 0, 0, 0, 0];
    this.ep = o ? o.ep.slice() : [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11];
    this.eo = o ? o.eo.slice() : [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
  }
  clone() { return new Cube(this); }
  cornerMultiply(m) {
    const cp = new Array(8);
    const co = new Array(8);
    for (let to = 0; to < 8; to++) {
      const from = m.cp[to];
      cp[to] = this.cp[from];
      co[to] = (this.co[from] + m.co[to]) % 3;
    }
    this.cp = cp;
    this.co = co;
    return this;
  }
  edgeMultiply(m) {
    const ep = new Array(12);
    const eo = new Array(12);
    for (let to = 0; to < 12; to++) {
      const from = m.ep[to];
      ep[to] = this.ep[from];
      eo[to] = (this.eo[from] + m.eo[to]) % 2;
    }
    this.ep = ep;
    this.eo = eo;
    return this;
  }
  // Applies move number m (face x 3 + power: 0 a quarter turn, 1 a half,
  // 2 a counter-quarter).
  turn(m) {
    const face = BASIC[(m / 3) | 0];
    for (let k = 0; k <= m % 3; k++) this.cornerMultiply(face).edgeMultiply(face);
    return this;
  }
  isSolved() {
    for (let i = 0; i < 8; i++) if (this.cp[i] !== i || this.co[i] !== 0) return false;
    for (let i = 0; i < 12; i++) if (this.ep[i] !== i || this.eo[i] !== 0) return false;
    return true;
  }
  // The facelet string.
  toFacelets() {
    const out = new Array(54);
    for (let i = 0; i < 6; i++) out[9 * i + 4] = FACES[i];
    for (let i = 0; i < 8; i++) for (let n = 0; n < 3; n++) out[CORNER_FACELET[i][(n + this.co[i]) % 3]] = CORNER_COLOR[this.cp[i]][n];
    for (let i = 0; i < 12; i++) for (let n = 0; n < 2; n++) out[EDGE_FACELET[i][(n + this.eo[i]) % 2]] = EDGE_COLOR[this.ep[i]][n];
    return out.join('');
  }
  static fromFacelets(s) {
    const cube = new Cube();
    for (let i = 0; i < 8; i++) {
      const facelets = CORNER_FACELET[i].map((x) => s[x]).join('');
      let found = false;
      for (let j = 0; j < 8; j++) {
        const colors = CORNER_COLOR[j];
        for (let o = 0; o < 3; o++) {
          if (facelets === colors.slice(o) + colors.slice(0, o)) {
            cube.cp[i] = j;
            // The orientation is the facelet index holding the U/D
            // colour; a rotation of o puts it at (3 - o) % 3.
            cube.co[i] = (3 - o) % 3;
            found = true;
            break;
          }
        }
        if (found) break;
      }
      if (!found) return null;
    }
    for (let i = 0; i < 12; i++) {
      const facelets = EDGE_FACELET[i].map((x) => s[x]).join('');
      let found = false;
      for (let j = 0; j < 12; j++) {
        const colors = EDGE_COLOR[j];
        for (let o = 0; o < 2; o++) {
          if (facelets === colors.slice(o) + colors.slice(0, o)) {
            cube.ep[i] = j;
            cube.eo[i] = o;
            found = true;
            break;
          }
        }
        if (found) break;
      }
      if (!found) return null;
    }
    return cube;
  }
}

const MOVE_NAMES = [];
for (let face = 0; face < 6; face++) {
  MOVE_NAMES.push(FACES[face], FACES[face] + '2', FACES[face] + "'");
}
const moveName = (m) => MOVE_NAMES[m];

// ------------------------------------------------------------- coordinates

// Binomial coefficients C(n, k), computed once (n <= 12).
const CNK = [];
for (let n = 0; n <= 12; n++) {
  CNK.push(new Array(13).fill(0));
  for (let k = 0; k <= n; k++) CNK[n][k] = k === 0 || k === n ? 1 : CNK[n - 1][k - 1] + CNK[n - 1][k];
}
const cnk = (n, k) => (k < 0 || k > n ? 0 : CNK[n][k]);
const FACT = [1, 1, 2, 6, 24, 120, 720, 5040, 40320, 362880, 3628800, 39916800, 479001600];

// Rotations of a slice of an array, used by the permutation coordinates.
function rotateLeft(arr, l, r) {
  const temp = arr[l];
  for (let i = l; i < r; i++) arr[i] = arr[i + 1];
  arr[r] = temp;
}
function rotateRight(arr, l, r) {
  const temp = arr[r];
  for (let i = r; i > l; i--) arr[i] = arr[i - 1];
  arr[l] = temp;
}

// A coordinate reads a permutation index for a subset of cubies. The
// subset values `lo..hi` (k of them) sit among `n` positions. The index is
// a combination index (which positions hold them) times k! plus a
// permutation rank. The rank is the rotation count: working from the
// largest position down, count how many left-rotations of the prefix it
// takes to bring each value home, and accumulate in mixed radix. The
// inverse rebuilds the order by rotating right by the extracted digits,
// smallest position first. `fromEnd` reads the positions from the far end
// instead (used for the slice coordinate, whose home positions are the
// last four edges).
class Coord {
  constructor(get, set) { this.get = get; this.set = set; }
}
function permCoord(part, getPerm, fromEnd, lo, hi, n) {
  const k = hi - lo + 1;
  const kf = FACT[k];
  const get = (cube) => {
    const perm = getPerm(cube);
    const order = new Array(k).fill(-1);
    let a = 0;
    let x = 0;
    if (fromEnd) {
      for (let j = n - 1; j >= 0; j--) {
        const v = perm[j];
        if (v >= lo && v <= hi) {
          a += cnk(n - 1 - j, x + 1);
          order[k - 1 - x] = v;
          x++;
        }
      }
    } else {
      for (let j = 0; j < n; j++) {
        const v = perm[j];
        if (v >= lo && v <= hi) {
          a += cnk(j, x + 1);
          order[x] = v;
          x++;
        }
      }
    }
    let b = 0;
    for (let j = k - 1; j >= 0; j--) {
      let c = 0;
      while (order[j] !== lo + j) {
        rotateLeft(order, 0, j);
        c++;
      }
      b = (j + 1) * b + c;
    }
    return a * kf + b;
  };
  const set = (cube, index) => {
    const perm = getPerm(cube);
    for (let i = 0; i < n; i++) perm[i] = -1;
    let a = (index / kf) | 0;
    let b = index % kf;
    const order = [];
    for (let j = 0; j < k; j++) order.push(lo + j);
    for (let j = 1; j < k; j++) {
      let t = b % (j + 1);
      b = (b / (j + 1)) | 0;
      while (t > 0) {
        rotateRight(order, 0, j);
        t--;
      }
    }
    let x = k - 1;
    if (fromEnd) {
      for (let j = 0; j < n; j++) {
        const c = cnk(n - 1 - j, x + 1);
        if (a - c >= 0) {
          perm[j] = order[k - 1 - x];
          a -= c;
          x--;
        }
      }
    } else {
      for (let j = n - 1; j >= 0; j--) {
        const c = cnk(j, x + 1);
        if (a - c >= 0) {
          perm[j] = order[x];
          a -= c;
          x--;
        }
      }
    }
    return cube;
  };
  return new Coord(get, set);
}

// The coordinates. Twist (3^7 = 2187) and flip (2^11 = 2048) are the usual
// mixed-radix orientation numbers. FRtoBR (11880) locates the four middle
// slice edges (FR, FL, BL, BR = edges 8-11) among the 12 edge positions,
// times their order. URFtoDLF (20160) locates six corners (URF..DLF) among
// the eight corner positions, times their order. URtoDF / URtoUL / UBtoDF
// locate the top/bottom edges among the twelve edge positions (only
// meaningful once the cube is in the phase-2 subgroup; see the search).
const N_TWIST = 2187;
const N_FLIP = 2048;
const N_FRtoBR = 11880;
const N_SLICE = 495; // 11880 / 24
const N_URFtoDLF = 20160;
const N_URtoDF = 20160;
const N_URtoUL = 1320;
const N_UBtoDF = 1320;
const N_PARITY = 2;
const N_SLICE2 = 24; // slice permutation count inside the phase-2 subgroup

function twistGet(cube) {
  let r = 0;
  for (let i = 0; i < 7; i++) r = r * 3 + cube.co[i];
  return r;
}
function twistSet(cube, index) {
  let parity = 0;
  for (let i = 6; i >= 0; i--) {
    cube.co[i] = index % 3;
    parity += cube.co[i];
    index = (index / 3) | 0;
  }
  cube.co[7] = (3 - (parity % 3)) % 3;
  return cube;
}
function flipGet(cube) {
  let r = 0;
  for (let i = 0; i < 11; i++) r = r * 2 + cube.eo[i];
  return r;
}
function flipSet(cube, index) {
  let parity = 0;
  for (let i = 10; i >= 0; i--) {
    cube.eo[i] = index % 2;
    parity += cube.eo[i];
    index = (index / 2) | 0;
  }
  cube.eo[11] = (2 - (parity % 2)) % 2;
  return cube;
}
function parityGet(cube) {
  let s = 0;
  for (let i = 0; i < 12; i++) for (let j = i + 1; j < 12; j++) if (cube.ep[i] > cube.ep[j]) s++;
  return s % 2;
}
const TWIST = new Coord(twistGet, twistSet);
const FLIP = new Coord(flipGet, flipSet);
const FRtoBR = permCoord('ep', (c) => c.ep, true, 8, 11, 12);
const URFtoDLF = permCoord('cp', (c) => c.cp, false, 0, 5, 8);
const URtoDF = permCoord('ep', (c) => c.ep, false, 0, 5, 12);
const URtoUL = permCoord('ep', (c) => c.ep, false, 0, 2, 12);
const UBtoDF = permCoord('ep', (c) => c.ep, false, 3, 5, 12);
const PARITY = new Coord(parityGet, () => { throw new Error('parity is read-only'); });

// ------------------------------------------------------------------ tables

// A move table: tab[i * 18 + m] is the coordinate after move m from i.
function moveTable(coord, size) {
  const tab = new Int32Array(size * 18);
  const cube = new Cube();
  for (let i = 0; i < size; i++) {
    coord.set(cube, i);
    for (let m = 0; m < 18; m++) {
      const probe = cube.clone().turn(m);
      tab[i * 18 + m] = coord.get(probe);
    }
  }
  return tab;
}

function buildMoveTables() {
  return {
    twist: moveTable(TWIST, N_TWIST),
    flip: moveTable(FLIP, N_FLIP),
    frtobr: moveTable(FRtoBR, N_FRtoBR),
    urftodlf: moveTable(URFtoDLF, N_URFtoDLF),
    urtodf: moveTable(URtoDF, N_URtoDF),
    urtoul: moveTable(URtoUL, N_URtoUL),
    ubtodf: moveTable(UBtoDF, N_UBtoDF),
  };
}

// Merge table: from the two phase-1 edge coordinates (each 0..335 once the
// cube is in the phase-2 subgroup) to the phase-2 edge coordinate. The two
// halves place their edges among the eight non-slice positions; if they
// claim the same position the pair cannot come from a real cube and the
// entry is -1 (never queried for a real phase-1 state).
function buildMerge() {
  const merge = new Int32Array(336 * 336);
  const a = new Cube();
  const b = new Cube();
  for (let x = 0; x < 336; x++) {
    for (let y = 0; y < 336; y++) {
      URtoUL.set(a, x);
      UBtoDF.set(b, y);
      let v = 0;
      for (let i = 0; i < 8; i++) {
        if (a.ep[i] !== -1) {
          if (b.ep[i] !== -1) {
            v = -1;
            break;
          }
          b.ep[i] = a.ep[i];
        }
      }
      merge[x * 336 + y] = v === -1 ? -1 : URtoDF.get(b);
    }
  }
  return merge;
}

// A pruning table: breadth-first search from the solved coordinate over
// the allowed moves. `next(state, m)` returns the successor coordinate.
function pruningTable(size, moves, next) {
  const tab = new Int8Array(size).fill(-1);
  tab[0] = 0;
  const queue = new Int32Array(size);
  let head = 0;
  let tail = 0;
  queue[tail++] = 0;
  while (head < tail) {
    const s = queue[head++];
    const d = tab[s];
    for (let k = 0; k < moves.length; k++) {
      const t = next(s, moves[k]);
      if (tab[t] < 0) {
        tab[t] = d + 1;
        queue[tail++] = t;
      }
    }
  }
  return tab;
}

// The phase-2 subgroup moves (U, U2, U', R2, F2, D, D2, D', L2, B2).
const MOVES2 = [0, 1, 2, 4, 7, 9, 10, 11, 13, 16];
// All 18 moves.
const MOVES1 = [];
for (let m = 0; m < 18; m++) MOVES1.push(m);

// A quarter turn permutes four cubies in a cycle (an odd permutation, so
// it flips corner parity); a half turn is two swaps (even, parity
// unchanged). m = face * 3 + power, power 1 is the half turn.
const parityAfter = (p, m) => (m % 3 === 1 ? p : 1 - p);

function buildPruningTables(mv) {
  const sliceTwist = pruningTable(N_SLICE * N_TWIST, MOVES1, (s, m) => {
    const twist = mv.twist[(((s / N_SLICE) | 0)) * 18 + m];
    const slice = (mv.frtobr[(s % N_SLICE) * 24 * 18 + m] / 24) | 0;
    return twist * N_SLICE + slice;
  });
  const sliceFlip = pruningTable(N_SLICE * N_FLIP, MOVES1, (s, m) => {
    const flip = mv.flip[(((s / N_SLICE) | 0)) * 18 + m];
    const slice = (mv.frtobr[(s % N_SLICE) * 24 * 18 + m] / 24) | 0;
    return flip * N_SLICE + slice;
  });
  const sliceURFtoDLFParity = pruningTable(N_SLICE2 * N_URFtoDLF * N_PARITY, MOVES2, (s, m) => {
    const p = s % N_PARITY;
    const slice = ((s / N_PARITY) | 0) % N_SLICE2;
    const urf = ((s / N_PARITY / N_SLICE2) | 0);
    return (mv.urftodlf[urf * 18 + m] * N_SLICE2 + mv.frtobr[slice * 18 + m]) * N_PARITY + parityAfter(p, m);
  });
  const sliceURtoDFParity = pruningTable(N_SLICE2 * N_URtoDF * N_PARITY, MOVES2, (s, m) => {
    const p = s % N_PARITY;
    const slice = ((s / N_PARITY) | 0) % N_SLICE2;
    const ur = ((s / N_PARITY / N_SLICE2) | 0);
    return (mv.urtodf[ur * 18 + m] * N_SLICE2 + mv.frtobr[slice * 18 + m]) * N_PARITY + parityAfter(p, m);
  });
  return { sliceTwist, sliceFlip, sliceURFtoDLFParity, sliceURtoDFParity };
}

// ------------------------------------------------------------------ search

// The search. Phase 1 is an iterative-deepening search into the subgroup
// <U, D, R2, F2, L2, B2>, guided by the sliceTwist / sliceFlip pruning
// tables; phase 2 is an iterative-deepening search inside the subgroup,
// guided by the sliceURFtoDLFParity / sliceURtoDFParity tables. Moves are
// pruned so the same face never turns twice in a row and opposite faces
// only ever appear in one order (U before D, R before L, F before B),
// which cannot lose a shortest solution because those moves commute.
// The search keeps improving on its best solution until a fixed node
// budget is spent, so its result depends on work done, never on the clock.
class Solver {
  constructor(mv, pr, merge) {
    this.mv = mv;
    this.pr = pr;
    this.merge = merge;
    this.nodes = 0;
    this.budget = 0;
    this.best = null;
    this.bestLen = Infinity;
    this.path = new Array(40).fill(0);
    this.path2 = new Array(40).fill(0);
    this.path2len = 0;
  }
  dist1(twist, flip, slice) {
    const a = this.pr.sliceTwist[twist * N_SLICE + slice];
    const b = this.pr.sliceFlip[flip * N_SLICE + slice];
    return a > b ? a : b;
  }
  dist2(urtodf, urftodlf, frtobr, parity) {
    const a = this.pr.sliceURFtoDLFParity[(urftodlf * N_SLICE2 + frtobr) * N_PARITY + parity];
    const b = this.pr.sliceURtoDFParity[(urtodf * N_SLICE2 + frtobr) * N_PARITY + parity];
    return a > b ? a : b;
  }
  // Solves `cube` within `nodeBudget` nodes; returns the best move list
  // found (or null if the budget ran out before any solution).
  solve(cube, nodeBudget) {
    this.nodes = 0;
    this.budget = nodeBudget;
    this.best = null;
    this.bestLen = Infinity;
    this.path2len = 0;
    const twist = TWIST.get(cube);
    const flip = FLIP.get(cube);
    const frtobr = FRtoBR.get(cube);
    const urftodlf = URFtoDLF.get(cube);
    const urtoul = URtoUL.get(cube);
    const ubtodf = UBtoDF.get(cube);
    const parity = PARITY.get(cube);
    const d1min = this.dist1(twist, flip, (frtobr / N_SLICE2) | 0);
    for (let d1 = d1min; d1 < this.bestLen && this.nodes < this.budget; d1++) {
      this.phase1(twist, flip, frtobr, urftodlf, urtoul, ubtodf, parity, d1, 0);
    }
    return this.best;
  }
  phase1(twist, flip, frtobr, urftodlf, urtoul, ubtodf, parity, togo, depth) {
    if (this.nodes >= this.budget) return;
    this.nodes++;
    // The slice combination is the high part of the FRtoBR coordinate
    // (FRtoBR = slice * 24 + perm).
    const slice = (frtobr / N_SLICE2) | 0;
    if (this.dist1(twist, flip, slice) > togo) return;
    if (togo === 0) {
      this.startPhase2(urftodlf, urtoul, ubtodf, frtobr, parity, depth);
      return;
    }
    const mv = this.mv;
    const prev = depth > 0 ? this.path[depth - 1] : -1;
    const prevFace = prev < 0 ? -1 : (prev / 3) | 0;
    for (let m = 0; m < 18; m++) {
      const face = (m / 3) | 0;
      if (face === prevFace || prevFace === face + 3) continue;
      this.path[depth] = m;
      this.phase1(
        mv.twist[twist * 18 + m], mv.flip[flip * 18 + m], mv.frtobr[frtobr * 18 + m],
        mv.urftodlf[urftodlf * 18 + m], mv.urtoul[urtoul * 18 + m], mv.ubtodf[ubtodf * 18 + m],
        parityAfter(parity, m), togo - 1, depth + 1,
      );
      if (this.nodes >= this.budget) return;
    }
  }
  startPhase2(urftodlf, urtoul, ubtodf, frtobr, parity, d1) {
    // In the subgroup the slice edges sit in the slice, so the two edge
    // coordinates are each below 336 and merge into the phase-2 coordinate.
    const urtodf = this.merge[urtoul * 336 + ubtodf];
    const slicePerm = frtobr % N_SLICE2;
    const d2min = this.dist2(urtodf, urftodlf, slicePerm, parity);
    this.path2len = 0;
    for (let togo = d2min; d1 + togo < this.bestLen && this.nodes < this.budget; togo++) {
      this.phase2(urtodf, urftodlf, slicePerm, parity, togo, d1);
    }
  }
  phase2(urtodf, urftodlf, frtobr, parity, togo, d1) {
    if (this.nodes >= this.budget) return;
    this.nodes++;
    if (this.dist2(urtodf, urftodlf, frtobr, parity) > togo) return;
    if (togo === 0) {
      if (urtodf === 0 && urftodlf === 0 && frtobr === 0 && parity === 0) {
        const len = d1 + (this.path2len || 0);
        if (len < this.bestLen) {
          this.bestLen = len;
          this.best = this.path.slice(0, d1).concat(this.path2.slice(0, this.path2len || 0));
        }
      }
      return;
    }
    const mv = this.mv;
    const depth = this.path2len || 0;
    const prev = depth > 0 ? this.path2[depth - 1] : d1 > 0 ? this.path[d1 - 1] : -1;
    const prevFace = prev < 0 ? -1 : (prev / 3) | 0;
    for (let k = 0; k < MOVES2.length; k++) {
      const m = MOVES2[k];
      const face = (m / 3) | 0;
      if (face === prevFace || prevFace === face + 3) continue;
      this.path2[depth] = m;
      this.path2len = depth + 1;
      this.phase2(
        mv.urtodf[urtodf * 18 + m], mv.urftodlf[urftodlf * 18 + m], mv.frtobr[frtobr * 18 + m],
        parityAfter(parity, m), togo - 1, d1,
      );
      if (this.nodes >= this.budget) return;
    }
    this.path2len = depth;
  }
}

// ------------------------------------------------------------------ driver

// The three phase-1 axes, as whole-cube rotations. A rotation rho gives a
// cubie permutation RHO (built by parsing the rotated solved cube). The
// axis state is the CONJUGATION RHO * cube * RHO^-1 (cubie
// multiplication): conjugation is an automorphism fixing the solved state,
// so the conjugated state has the same distance from solved but a
// different phase-1 axis. Solving it with the standard (U/D-axis) solver
// and mapping each move's face by rho's face permutation gives a solution
// for the original cube. A bare facelet rotation does NOT do this (it
// moves the centres, changes the distance, and the rotated cube is not
// even a 1-move state when the original is). Colour relabelling alone is
// NOT this either: it only renames letters, commutes with moves, and
// leaves a recoloured cube, not the canonical solved state the checker
// demands. Every mapped-back solution is replayed on the original cube
// and checked with isSolved() before it is used.
//
// Rotations are 3D: x right, y up, z front. Faces: U +y, R +x, F +z,
// D -y, L -x, B -z. forward(face, r, c) gives a facelet's 3D position;
// faceRC(face, x, y, z) gives its (r, c) on that face. rho0 = identity
// (axis U/D), rho1 = Rz90, sends R->U (axis R/L); rho2 = Rx270, sends
// F->U (axis F/B).
const FACE_NORM = [[0, 1, 0], [1, 0, 0], [0, 0, 1], [0, -1, 0], [-1, 0, 0], [0, 0, -1]];
function fwdPos(face, r, c) {
  if (face === 0) return [c - 1, 1, r - 1];
  if (face === 1) return [1, 1 - r, 1 - c];
  if (face === 2) return [c - 1, 1 - r, 1];
  if (face === 3) return [c - 1, -1, 1 - r];
  if (face === 4) return [-1, 1 - r, c - 1];
  return [1 - c, 1 - r, -1];
}
// (r, c) of a facelet on the given face at 3D position (x, y, z).
function faceRC(face, x, y, z) {
  if (face === 0) return [z + 1, x + 1];
  if (face === 1) return [1 - y, 1 - z];
  if (face === 2) return [1 - y, x + 1];
  if (face === 3) return [1 - z, x + 1];
  if (face === 4) return [1 - y, z + 1];
  return [1 - y, 1 - x];
}
const ROT_MATS = [
  (x, y, z) => [x, y, z],
  (x, y, z) => [-y, x, z],
  (x, y, z) => [x, z, -y],
];
function buildRotations() {
  return ROT_MATS.map((mat) => {
    const posPerm = new Array(54);
    for (let face = 0; face < 6; face++) {
      for (let r = 0; r < 3; r++) {
        for (let c = 0; c < 3; c++) {
          // Rotate the facelet's position AND its face normal; the new
          // face comes from the rotated normal, (r, c) from the position.
          const [x, y, z] = fwdPos(face, r, c);
          const [nx, ny, nz] = mat(x, y, z);
          const n = FACE_NORM[face];
          const [nnx, nny, nnz] = mat(n[0], n[1], n[2]);
          const nf = FACE_NORM.findIndex((v) => v[0] === nnx && v[1] === nny && v[2] === nnz);
          const [nr, nc] = faceRC(nf, nx, ny, nz);
          posPerm[face * 9 + r * 3 + c] = nf * 9 + nr * 3 + nc;
        }
      }
    }
    const facePerm = new Array(6);
    for (let face = 0; face < 6; face++) {
      const [nx, ny, nz] = mat(...FACE_NORM[face]);
      facePerm[face] = FACE_NORM.findIndex((n) => n[0] === nx && n[1] === ny && n[2] === nz);
    }
    const invFace = new Array(6);
    for (let f = 0; f < 6; f++) invFace[facePerm[f]] = f;
    return { posPerm, facePerm, invFace };
  });
}
const ROTATIONS = buildRotations();
const rotateFacelets = (s, rot) => {
  const out = new Array(54);
  for (let i = 0; i < 54; i++) out[rot.posPerm[i]] = s[i];
  return out.join('');
};
const mapBackMoves = (moves, rot) =>
  moves.map((m) => rot.facePerm[(m / 3) | 0] * 3 + (m % 3));

const NODES_PER_AXIS = Number(process.env.RUBIKS_NODES_PER_AXIS || 10000000);
// Stage-B budget: the short solutions (long phase-1, e.g. d1=14/d2=1) sit
// deep in the phase-1 enumeration and only appear past ~45M nodes
// (i004: 20 moves at 15M/30M/45M, 15 moves at 60M). Stage B re-solves
// the single worst cube at this budget; direct views only, to fit the
// 60s wall (3 x 60M ~= 13s on top of stage A's ~32s).
const BIG_NODES_PER_AXIS = Number(process.env.RUBIKS_BIG_NODES_PER_AXIS || 60000000);
// Inverse-view budget: cheaper lottery views (5M) — they find shorter
// solutions on cubes where the direct views plateau (practice: i006 20->19,
// i010 20->17) and can only add solutions, never take any away.
const INV_NODES_PER_AXIS = Number(process.env.RUBIKS_INV_NODES_PER_AXIS || 3000000);
// invertMoves(S) = S^-1 as a move sequence: reverse order, invert each move
// (quarter turns swap direction, half turns stay). If S solves the inverse
// cube, S^-1 solves the original cube.
const invertMoves = (moves) => {
  const out = new Array(moves.length);
  for (let i = 0; i < moves.length; i++) {
    const m = moves[moves.length - 1 - i];
    const f = (m / 3) | 0, p = m % 3;
    out[i] = f * 3 + (p === 1 ? 1 : (p === 0 ? 2 : 0));
  }
  return out;
};

// Cubie multiplication: multiplyCubes(A, B) applies A first, then B.
// invertCube returns the inverse cubie permutation.
function multiplyCubes(A, B) {
  return A.clone().cornerMultiply(B).edgeMultiply(B);
}
function invertCube(c) {
  const inv = new Cube();
  for (let i = 0; i < 8; i++) { inv.cp[c.cp[i]] = i; inv.co[c.cp[i]] = (3 - c.co[i]) % 3; }
  for (let i = 0; i < 12; i++) { inv.ep[c.ep[i]] = i; inv.eo[c.ep[i]] = c.eo[i]; }
  return inv;
}
const SOLVED_FACELETS = 'UUUUUUUUURRRRRRRRRFFFFFFFFFDDDDDDDDDLLLLLLLLLBBBBBBBBB';
// The rotations as cubie permutations: parse the rotated solved cube
// (V1's fromFacelets ignores the permuted centres).
const RHO = ROTATIONS.map((rot) => Cube.fromFacelets(rotateFacelets(SOLVED_FACELETS, rot)));
const RHO_INV = RHO.map((r) => invertCube(r));

function testConj() {
  // Brute-force: conjugate a 1-move scramble (both orders) and check it
  // is still 1 move from solved; then solve it and check both move maps.
  for (const scr of [0, 3, 6, 9, 12, 15]) {
    const cube = new Cube().turn(scr);
    const want = ((scr / 3) | 0) * 3 + ((3 - (scr % 3)) % 3);
    for (let a = 1; a < 3; a++) {
      const rho = RHO[a];
      const rhoInv = RHO_INV[a];
      const conjA = multiplyCubes(multiplyCubes(rho, cube), rhoInv); // rho, then c, then rho^-1
      const conjB = multiplyCubes(multiplyCubes(rhoInv, cube), rho); // rho^-1, then c, then rho
      for (const [name, conj] of [['A', conjA], ['B', conjB]]) {
        let solvedBy = -1;
        for (let m = 0; m < 18; m++) {
          if (multiplyCubes(conj, new Cube().turn(m)).isSolved()) { solvedBy = m; break; }
        }
        console.error(`scramble ${moveName(scr)} (want ${moveName(want)}) axis ${a} conj${name}: solvedBy=${solvedBy < 0 ? 'NONE' : moveName(solvedBy)}`);
      }
    }
  }
}

function testSymmetry() {
  // Verifies the rotation machinery on random cubes: for each random
  // scramble, rotating by rho, solving, and conjugating the moves back
  // must solve the ORIGINAL cube canonically (isSolved), on every axis.
  // Also checks the position maps are genuine permutations.
  for (let a = 0; a < 3; a++) {
    const seen = new Set(ROTATIONS[a].posPerm);
    if (seen.size !== 54) throw new Error(`axis ${a}: posPerm is not a permutation`);
    if (new Set(ROTATIONS[a].facePerm).size !== 6) throw new Error(`axis ${a}: facePerm is not a permutation`);
  }
  const mv = buildMoveTables();
  const pr = buildPruningTables(mv);
  const merge = buildMerge();
  const solver = new Solver(mv, pr, merge);
  let seed = 987654321;
  const rnd = () => { seed = (seed * 1103515245 + 12345) & 0x7fffffff; return seed; };
  let checked = 0;
  for (let trial = 0; trial < 12; trial++) {
    const cube = new Cube();
    const nMoves = 16 + (rnd() % 3);
    for (let i = 0; i < nMoves; i++) cube.turn(rnd() % 18);
    const facelets = cube.toFacelets();
    for (let a = 0; a < 3; a++) {
      const conj = multiplyCubes(multiplyCubes(RHO[a], cube), RHO_INV[a]);
      const moves = solver.solve(conj, 3000000);
      if (!moves) throw new Error(`axis ${a}: no solution in probe budget`);
      // Diagnose: do the solver's moves even solve the conjugated state?
      const conjCheck = conj.clone();
      for (const m of moves) conjCheck.turn(m);
      if (!conjCheck.isSolved()) {
        console.error(`  trial ${trial} axis ${a}: SOLVER BUG — moves do not solve the conjugated state (len ${moves.length})`);
        throw new Error(`axis ${a}: solver returned an invalid solution for the conjugated state`);
      }
      const back = mapBackMoves(moves, ROTATIONS[a]);
      const check = cube.clone();
      for (const m of back) check.turn(m);
      if (!check.isSolved()) {
        console.error(`  trial ${trial} axis ${a}: MAP BUG — solver moves solve conjugated state (len ${moves.length}) but mapped-back does not solve original; mapped=[${back.map(moveName).join(' ')}]`);
        throw new Error(`axis ${a}: mapped-back solution does not solve the original cube`);
      }
      checked++;
    }
    console.error(`  trial ${trial}: scramble ${nMoves} moves, all 3 axes map back and solve`);
  }
  console.error(`symmetry test passed (${checked} axis-solves verified)`);
}

function testRealCubes() {
  // Verifies move tables against real cubes: scramble a solved cube with
  // random moves, then check each coordinate's transition matches its table.
  const mv = buildMoveTables();
  const coords = [
    ['twist', TWIST, N_TWIST, mv.twist], ['flip', FLIP, N_FLIP, mv.flip],
    ['frtobr', FRtoBR, N_FRtoBR, mv.frtobr], ['urftodlf', URFtoDLF, N_URFtoDLF, mv.urftodlf],
    ['urtodf', URtoDF, N_URtoDF, mv.urtodf], ['urtoul', URtoUL, N_URtoUL, mv.urtoul],
    ['ubtodf', UBtoDF, N_UBtoDF, mv.ubtodf],
  ];
  let seed = 12345;
  const rnd = () => { seed = (seed * 1103515245 + 12345) & 0x7fffffff; return seed; };
  let bad = 0;
  for (let trial = 0; trial < 200; trial++) {
    const cube = new Cube();
    const nMoves = 5 + (rnd() % 15);
    for (let i = 0; i < nMoves; i++) cube.turn(rnd() % 18);
    const m = rnd() % 18;
    for (const [name, coord, size, tab] of coords) {
      const before = coord.get(cube);
      const after = cube.clone().turn(m);
      const got = coord.get(after);
      // URtoDF is only defined inside the phase-2 subgroup (its value
      // exceeds the table range outside it); skip it there.
      if (name === 'urtodf' && before >= N_URtoDF) continue;
      const want = tab[before * 18 + m];
      if (got !== want) {
        if (bad < 5) console.error(`  ${name}: cube coord ${before} + move ${m} -> direct ${got}, table ${want}`);
        bad++;
      }
    }
  }
  console.error(`real-cube move-table test: ${bad} mismatches over 200 trials`);
  if (bad > 0) throw new Error('move table wrong for real cubes');
  // Also verify the G1 property: after only phase-2 moves, urtoul/ubtodf < 336.
  const cube = new Cube();
  for (let i = 0; i < 30; i++) cube.turn(MOVES2[rnd() % MOVES2.length]);
  const u1 = URtoUL.get(cube);
  const u2 = UBtoDF.get(cube);
  console.error(`  phase-2-only cube: urtoul=${u1} ubtodf=${u2} (both must be < 336)`);
  if (u1 >= 336 || u2 >= 336) throw new Error('G1 range property fails');
  console.error('real-cube tests passed');
}

function testCoords() {
  const coords = [
    ['twist', TWIST, N_TWIST], ['flip', FLIP, N_FLIP], ['frtobr', FRtoBR, N_FRtoBR],
    ['urftodlf', URFtoDLF, N_URFtoDLF], ['urtodf', URtoDF, N_URtoDF],
    ['urtoul', URtoUL, N_URtoUL], ['ubtodf', UBtoDF, N_UBtoDF],
  ];
  for (const [name, coord, size] of coords) {
    const cube = new Cube();
    let bad = 0;
    for (let i = 0; i < size; i++) {
      coord.set(cube, i);
      const back = coord.get(cube);
      if (back !== i) { if (bad < 3) console.error(`  ${name}: set(${i}) -> get() = ${back}`); bad++; }
    }
    console.error(`  ${name}: ${size} values, ${bad} mismatches`);
    if (bad > 0) throw new Error(`coordinate ${name} failed round-trip`);
  }
  // Move-table consistency: applying a move then reading the coordinate
  // must match the table entry.
  const mv = buildMoveTables();
  for (const [name, coord, size] of coords) {
    const tab = mv[name === 'frtobr' ? 'frtobr' : name === 'urftodlf' ? 'urftodlf' : name === 'urtodf' ? 'urtodf' : name === 'urtoul' ? 'urtoul' : name === 'ubtodf' ? 'ubtodf' : name];
    const cube = new Cube();
    let bad = 0;
    const step = Math.max(1, (size / 200) | 0);
    for (let i = 0; i < size; i += step) {
      coord.set(cube, i);
      for (let m = 0; m < 18; m++) {
        const probe = cube.clone().turn(m);
        const expect = coord.get(probe);
        if (tab[i * 18 + m] !== expect) { if (bad < 3) console.error(`  ${name}: table[${i}][${m}] = ${tab[i * 18 + m]}, direct = ${expect}`); bad++; }
      }
    }
    console.error(`  ${name} move table: ${bad} mismatches (sampled)`);
    if (bad > 0) throw new Error(`move table ${name} inconsistent`);
  }
  console.error('coordinate tests passed');
}


// Solve one cube on the given views; returns the shortest verified move
// list (or null). `views` is a list of [sourceCube, isInverse, budget].
// Every candidate is replayed on the ORIGINAL cube and checked with
// isSolved() before it can win.
function solveCube(cube, solver, views) {
  let best = null;
  for (const [src, isInv, budget] of views) {
    for (let a = 0; a < 3; a++) {
      const conj = multiplyCubes(multiplyCubes(RHO[a], src), RHO_INV[a]);
      const moves = solver.solve(conj, budget);
      if (!moves) continue;
      const back = mapBackMoves(moves, ROTATIONS[a]);
      const solved = isInv ? invertMoves(back) : back;
      const check = cube.clone();
      for (const m of solved) check.turn(m);
      if (!check.isSolved()) throw new Error(`view ${isInv ? 'inv' : 'dir'} axis ${a} solution does not solve cube`);
      if (!best || solved.length < best.length) best = solved;
    }
  }
  return best;
}

function main() {
  if (process.env.TEST_COORDS) { testCoords(); return; }
  if (process.env.TEST_REAL) { testRealCubes(); return; }
  if (process.env.TEST_SYM) { testSymmetry(); return; }
  if (process.env.TEST_CONJ) { testConj(); return; }
  const inputDir = process.env.MAKEFUN_INPUT_DIR || '/input';
  const outputDir = process.env.MAKEFUN_OUTPUT_DIR || '/output';
  const mv = buildMoveTables();
  const pr = buildPruningTables(mv);
  const merge = buildMerge();
  const solver = new Solver(mv, pr, merge);
  const ids = readdirSync(inputDir)
    .filter((d) => /^[a-z]\d{3}$/.test(d))
    .sort();
  const cubes = new Map();
  for (const id of ids) {
    const facelets = readFileSync(join(inputDir, id, 'cube.txt'), 'utf8').trim();
    const cube = Cube.fromFacelets(facelets);
    if (!cube) throw new Error(`invalid cube ${id}`);
    cubes.set(id, cube);
  }
  // Stage A (V3): six views per cube (3 direct @ 15M, 3 inverse @ 5M).
  const best = new Map();
  for (const id of ids) {
    const cube = cubes.get(id);
    const moves = solveCube(cube, solver, [
      [cube, false, NODES_PER_AXIS],
      [invertCube(cube), true, INV_NODES_PER_AXIS],
    ]);
    if (!moves) throw new Error(`no solution found for ${id}`);
    best.set(id, moves);
  }
  // Stage B: re-solve the single worst cube (longest stage-A solution;
  // ties -> first in sorted order) with a 60M budget on the direct views
  // only. The short solutions live at long phase-1 (d1=14) and need the
  // deep enumeration; keep the better of the two stages. Deterministic:
  // node budgets only, no wall clock anywhere.
  let worstId = null;
  for (const id of ids) {
    if (!worstId || best.get(id).length > best.get(worstId).length) worstId = id;
  }
  if (worstId) {
    const cube = cubes.get(worstId);
    const better = solveCube(cube, solver, [[cube, false, BIG_NODES_PER_AXIS]]);
    if (better && better.length < best.get(worstId).length) {
      console.error(`stage B: ${worstId} ${best.get(worstId).length} -> ${better.length}`);
      best.set(worstId, better);
    } else {
      console.error(`stage B: ${worstId} no improvement (stays ${best.get(worstId).length})`);
    }
  }
  for (const id of ids) {
    const outDir = join(outputDir, id);
    mkdirSync(outDir, { recursive: true });
    writeFileSync(join(outDir, 'solution.txt'), best.get(id).map(moveName).join(' ') + '\n');
  }
}

main();
