'use strict';
/*
 * Cross-card negative mining.
 *
 * Distance between two images is the squared Euclidean distance between the
 * outputs of POST /v1/infer for their features, all evaluated at one online
 * version.  We deliberately reuse the same centring / scaling used by
 * Coordinator#infer, so a distance is exactly the squared distance between
 * the two inference vectors.
 *
 * Every valid pair p (anchor a_p, positive q_p) receives one negative image
 * n_p that
 *   - belongs to a different class than the pair,
 *   - is strictly farther from the anchor than the positive is,
 *   - is used by no other pair in the same request,
 * while the batch objective
 *     max_p ( d(n_p, a_p) - d(q_p, a_p) )        ("gap")
 * is as small as possible.  If no such assignment exists the batch is
 * unsolvable and nothing is returned.
 *
 * Solver
 * ------
 * This is a bottleneck assignment problem.  For a threshold T, edge p -> n is
 * usable iff gap(p, n) <= T; a perfect matching is then found with
 * Hopcroft-Karp.  The optimum is the smallest T admitting a perfect matching,
 * and it is one of the edge gaps, so we bisect over the sorted distinct gaps.
 *
 * Only the P cheapest usable negatives of each pair ever need to be
 * considered (classical n-cheapest rule: if a pair used a costlier column, at
 * most P-1 of its P cheapest are taken by the other P-1 pairs, so it can move
 * to a free one without raising the maximum).  The graph therefore has at most
 * P x P edges no matter how many candidate images exist.  Candidates are
 * streamed one at a time and projected on the fly, so mining needs O(P^2)
 * extra memory on top of the stored candidate features.
 *
 * Tie-breaking is canonical: pairs are ordered by pair id, candidates by image
 * id, and each pair (in that order) takes the smallest candidate id that still
 * admits a perfect matching at the optimal threshold.  The result therefore
 * depends only on the sets involved, not on request order or grouping.
 *
 * Positives only define (and are reported through) each pair's gap; the set of
 * usable negatives is decided by geometry, not by the reported gap.  A pair
 * may therefore end up with a gap above the batch optimum (it simply is not
 * the bottleneck), while the optimum itself is exactly
 *   min over assignments of max_p gap_p.
 */

/** Squared L2 distance between two equal-length vectors. */
function sqDist(u, v) {
  let s = 0;
  for (let i = 0; i < u.length; i++) {
    const d = u[i] - v[i];
    s += d * d;
  }
  return s;
}

/**
 * Per-pair top-P cheapest usable negatives, streamed over candidates.
 *
 * @param {object} p
 * @param {Array<{id:string,label:string,anchor:Float64Array,positive:Float64Array}>} p.pairs
 *        already sorted by pair id
 * @param {number} p.candidateCount number of candidate images
 * @param {function(number): string} p.candidateLabel
 *        labels in canonical candidate-id order
 * @param {function(number): Float64Array} p.candidateFeat
 *        features in canonical candidate-id order (no per-image objects)
 * @param {function(Float64Array): Float64Array} p.project  inference output
 * @returns {Array<{cols:Int32Array, gaps:Float64Array}>} per pair, cols ascending
 */
function selectEdges({ pairs, candidateCount, candidateLabel, candidateFeat, project }) {
  const P = pairs.length;
  const limit = Math.max(1, P);
  const pairOut = pairs.map((pair) => {
    const anchorOut = project(pair.anchor);
    const positiveOut = project(pair.positive);
    return { label: pair.label, anchorOut, dPos: sqDist(positiveOut, anchorOut) };
  });

  const best = pairOut.map(() => ({ cols: [], gaps: [] })); // descending gap, length <= limit

  for (let n = 0; n < candidateCount; n++) {
    const label = candidateLabel(n);
    const needed = [];
    for (let r = 0; r < P; r++) if (pairOut[r].label !== label) needed.push(r);
    if (needed.length === 0) continue;
    const out = project(candidateFeat(n));
    for (let i = 0; i < needed.length; i++) {
      const r = needed[i];
      const gap = sqDist(out, pairOut[r].anchorOut) - pairOut[r].dPos;
      if (!Number.isFinite(gap) || gap <= 0) continue;
      const bucket = best[r];
      const len = bucket.gaps.length;
      if (len === limit && gap >= bucket.gaps[len - 1]) continue;
      let pos = len;
      while (pos > 0 && bucket.gaps[pos - 1] > gap) pos--;
      bucket.gaps.splice(pos, 0, gap);
      bucket.cols.splice(pos, 0, n);
      if (bucket.gaps.length > limit) {
        bucket.gaps.pop();
        bucket.cols.pop();
      }
    }
  }

  return best.map((bucket) => {
    const order = bucket.cols.map((c, i) => i).sort((i, j) => bucket.cols[i] - bucket.cols[j]);
    return {
      cols: Int32Array.from(order.map((i) => bucket.cols[i])),
      gaps: Float64Array.from(order.map((i) => bucket.gaps[i])),
    };
  });
}

/** Edges with gap <= T, columns ascending. */
function adjacencyAt(edges, T, rows) {
  const adj = new Array(rows);
  for (let r = 0; r < rows; r++) {
    const { cols, gaps } = edges[r];
    const out = [];
    for (let i = 0; i < cols.length; i++) if (gaps[i] <= T) out.push(cols[i]);
    adj[r] = out;
  }
  return adj;
}

/** Hopcroft-Karp; pair -> candidate (-1 unmatched), or null if not perfect. */
function hopcroftKarp(adj, rows, cols) {
  const INF = 1 << 30;
  const matchL = new Int32Array(rows).fill(-1);
  const matchR = new Int32Array(cols).fill(-1);
  const dist = new Int32Array(rows);
  const queue = new Int32Array(rows);

  const bfs = () => {
    let qh = 0;
    let qt = 0;
    let reachableFree = false;
    for (let r = 0; r < rows; r++) {
      if (matchL[r] === -1) {
        dist[r] = 0;
        queue[qt++] = r;
      } else {
        dist[r] = INF;
      }
    }
    while (qh < qt) {
      const r = queue[qh++];
      const out = adj[r];
      for (let i = 0; i < out.length; i++) {
        const owner = matchR[out[i]];
        if (owner === -1) reachableFree = true;
        else if (dist[owner] === INF) {
          dist[owner] = dist[r] + 1;
          queue[qt++] = owner;
        }
      }
    }
    return reachableFree;
  };

  const dfs = (r) => {
    const out = adj[r];
    for (let i = 0; i < out.length; i++) {
      const c = out[i];
      const owner = matchR[c];
      if (owner === -1 || (dist[owner] === dist[r] + 1 && dfs(owner))) {
        matchL[r] = c;
        matchR[c] = r;
        return true;
      }
    }
    dist[r] = INF;
    return false;
  };

  for (let r = 0; r < rows; r++) if (adj[r].length === 0) return null;

  // Seed greedily, then augment in phases.
  for (let r = 0; r < rows; r++) {
    for (let i = 0; i < adj[r].length; i++) {
      if (matchR[adj[r][i]] === -1) {
        matchL[r] = adj[r][i];
        matchR[adj[r][i]] = r;
        break;
      }
    }
  }
  let matched = 0;
  for (let r = 0; r < rows; r++) if (matchL[r] !== -1) matched += 1;
  while (matched < rows && bfs()) {
    for (let r = 0; r < rows; r++) {
      if (matchL[r] === -1 && dfs(r)) matched += 1;
    }
  }
  return matched === rows ? matchL : null;
}

function matchAt(edges, T, rows, cols) {
  return hopcroftKarp(adjacencyAt(edges, T, rows), rows, cols);
}

/**
 * Alternating-path search from an unmatched pair to a free candidate.
 * `locked` pairs may not move; `forbidden` column may not be used.
 * Returns [{row, col}] on the path or null.
 */
function findPath(startRow, forbidden, adj, matchR, locked, rows, cols) {
  const seenRow = new Uint8Array(rows);
  const seenCol = new Uint8Array(cols);
  const stack = [{ row: startRow, i: 0, col: -1 }];
  seenRow[startRow] = 1;
  while (stack.length > 0) {
    const frame = stack[stack.length - 1];
    const out = adj[frame.row];
    let descended = false;
    while (frame.i < out.length) {
      const c = out[frame.i++];
      if (c === forbidden || seenCol[c]) continue;
      if (matchR[c] === -1) {
        frame.col = c;
        return stack.map((f) => ({ row: f.row, col: f.col }));
      }
      const owner = matchR[c];
      if (locked[owner] || seenRow[owner]) continue;
      seenCol[c] = 1;
      frame.col = c;
      seenRow[owner] = 1;
      stack.push({ row: owner, i: 0, col: -1 });
      descended = true;
      break;
    }
    if (!descended) stack.pop();
  }
  return null;
}

/**
 * Lexicographically smallest assignment at `threshold` (pair order, then
 * candidate order).  Starts from any perfect matching and repeatedly moves a
 * pair to a smaller candidate while keeping a perfect matching, by relocating
 * the displaced pair along an alternating path.
 */
function canonicalize(edges, threshold, initial, rows, cols) {
  const adj = adjacencyAt(edges, threshold, rows);
  const matchL = Int32Array.from(initial);
  const matchR = new Int32Array(cols).fill(-1);
  for (let r = 0; r < rows; r++) if (matchL[r] !== -1) matchR[matchL[r]] = r;

  const locked = new Uint8Array(rows);
  for (let r = 0; r < rows; r++) {
    const current = matchL[r];
    const out = adj[r];
    for (let i = 0; i < out.length; i++) {
      const c = out[i];
      if (c >= current) break;
      const owner = matchR[c];
      if (owner === -1) {
        matchR[current] = -1;
        matchL[r] = c;
        matchR[c] = r;
        break;
      }
      if (locked[owner]) continue;

      matchL[r] = -1;
      matchL[owner] = -1;
      matchR[current] = -1;
      matchR[c] = -1;
      const path = findPath(owner, c, adj, matchR, locked, rows, cols);
      if (path) {
        for (let k = 0; k < path.length; k++) {
          matchL[path[k].row] = path[k].col;
          matchR[path[k].col] = path[k].row;
        }
        matchL[r] = c;
        matchR[c] = r;
        break;
      }
      matchL[r] = current;
      matchR[current] = r;
      matchL[owner] = c;
      matchR[c] = owner;
    }
    locked[r] = 1;
  }
  return matchL;
}

/**
 * Solve the bottleneck assignment over the selected edges.
 *
 * @returns {{feasible:boolean, assignment:(Int32Array|null), threshold:(number|null)}}
 */
function solve(edges, rows, cols) {
  if (rows === 0) return { feasible: true, assignment: new Int32Array(0), threshold: 0 };
  if (cols === 0) return { feasible: false, assignment: null, threshold: null };

  const values = [];
  for (let r = 0; r < rows; r++) {
    const gaps = edges[r].gaps;
    for (let i = 0; i < gaps.length; i++) values.push(gaps[i]);
  }
  if (values.length === 0) return { feasible: false, assignment: null, threshold: null };
  values.sort((a, b) => a - b);
  const distinct = [];
  for (let i = 0; i < values.length; i++) {
    if (i === 0 || values[i] !== values[i - 1]) distinct.push(values[i]);
  }

  const top = distinct[distinct.length - 1];
  if (!matchAt(edges, top, rows, cols)) {
    return { feasible: false, assignment: null, threshold: null };
  }
  let lo = 0;
  let hi = distinct.length - 1;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (matchAt(edges, distinct[mid], rows, cols)) hi = mid;
    else lo = mid + 1;
  }
  const threshold = distinct[lo];
  const initial = matchAt(edges, threshold, rows, cols);
  if (!initial) return { feasible: false, assignment: null, threshold: null };
  const assignment = canonicalize(edges, threshold, initial, rows, cols);
  return { feasible: true, assignment, threshold };
}

module.exports = { sqDist, selectEdges, solve };
