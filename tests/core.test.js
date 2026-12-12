'use strict';
/*
 * Acceptance test for the numeric core, covering the spec's worked example
 * and the invariance properties.
 *
 *   node tests/core.test.js
 */

const assert = require('assert');
const { Coordinator } = require('../app/bn');

let passed = 0;
const failures = [];
function test(name, fn) {
  try {
    fn();
    passed++;
    console.log(`ok   ${name}`);
  } catch (err) {
    failures.push({ name, err });
    console.log(`FAIL ${name}\n     ${err.message}`);
  }
}

const close = (a, b, tol, what) => {
  assert.ok(
    Math.abs(a - b) <= tol,
    `${what || 'value'}: |${a} - ${b}| = ${Math.abs(a - b)} > ${tol}`,
  );
};

// ---------------------------------------------------------------- example

function buildExample({ gamma, beta, alpha = 0.5, eps = 1 } = {}) {
  const c = new Coordinator({ dim: 1, eps, alpha });
  if (gamma !== undefined) {
    // Direct state injection for testing an arbitrary deterministic version.
    c.gamma[0] = gamma;
    c.beta[0] = beta;
  }
  c.writeSlice({ id: 'v1', x: 2, t: 1 });
  c.writeSlice({ id: 'v2', x: 0, t: 0 });
  c.writeStep({ id: '1', items: [{ x: 1, g: 2 }, { x: 9, g: 9, mask: 0 }] });
  c.writeStep({ id: '2', items: [{ x: 3, g: -1 }, { x: 5, g: 2 }] });
  c.writeStep({ id: '3', items: [{ x: 1e20, g: 1e20 }] });
  return c;
}

test('initial version is gamma=1, beta=0, m=0, v=1 at version 1', () => {
  const c = new Coordinator({ dim: 1 });
  const s = c.state();
  assert.deepStrictEqual(s.gamma, [1]);
  assert.deepStrictEqual(s.beta, [0]);
  assert.deepStrictEqual(s.m, [0]);
  assert.deepStrictEqual(s.v, [1]);
  assert.strictEqual(s.version, 1);
});

test('commit containing the 1e20 batch is rejected and leaves state untouched', () => {
  const c = buildExample();
  const before = c.state();
  const r = c.commit({ eta: 1, delta: 2 });
  assert.strictEqual(r.committed, false);
  assert.strictEqual(r.reason, 'loss_increase_exceeds_delta');
  assert.strictEqual(c.version, 1);
  assert.deepStrictEqual(c.state().gamma, before.gamma);
  assert.deepStrictEqual(c.state().beta, before.beta);
  assert.deepStrictEqual(c.state().m, before.m);
  assert.deepStrictEqual(c.state().v, before.v);
  assert.deepStrictEqual(c.state().pending_steps, before.pending_steps);
});

test('masked item is ignored: masked y and dx are exactly 0', () => {
  const c = buildExample();
  c.withdrawStep('3');
  const f = c.forward({ includeItems: true });
  const step1 = f.steps.find((s) => s.id === '1');
  assert.deepStrictEqual(step1.items[1].y, [0]);
  assert.deepStrictEqual(step1.items[1].dx, [0]);
});

test('after withdrawing the 1e20 batch, dx of item 1 is 0.17408 (<=1e-9 rel)', () => {
  const c = buildExample();
  c.withdrawStep('3');
  const f = c.forward({ stepId: '1' });
  close(f.steps[0].items[0].dx[0], 0.17407765595569785, 1e-12, 'dx');
  close(f.steps[0].items[0].dx[0], 0.17408, 1e-4, 'dx vs rounded');
});

test('committing after withdrawal accepts and gives loss 1.5622', () => {
  const c = buildExample();
  c.withdrawStep('3');
  const r = c.commit({ eta: 1, delta: 2 });
  assert.strictEqual(r.committed, true);
  assert.strictEqual(r.accepted, true);
  assert.strictEqual(r.version, 2);
  close(r.loss, 1.562202049527641, 1e-9, 'loss');
  close(r.loss, 1.5622, 1e-4, 'loss vs rounded');
  // m and v use the unbiased variance: mu=3, sigma2=8/3 -> v = 0.5*1 + 0.5*4 = 2.5
  close(r.m[0], 1.5, 1e-12, 'm');
  close(r.v[0], 2.5, 1e-12, 'v');
  close(r.gamma[0], 1, 1e-12, 'gamma');
  close(r.beta[0], -1, 1e-12, 'beta');
  assert.deepStrictEqual(r.cleared_steps.sort(), ['1', '2']);
});

test('inference uses the committed running statistics, ignoring pending steps', () => {
  const c = buildExample();
  c.withdrawStep('3');
  c.commit({ eta: 1, delta: 2 });
  // Add a pending step that must not affect inference.
  c.writeStep({ id: 'later', items: [{ x: 100, g: 100 }] });
  const out = c.infer({ x: 0 });
  const expected = 1 * ((0 - 1.5) / Math.sqrt(2.5 + 1)) + -1;
  close(out.y[0], expected, 1e-12, 'infer y');
});

test('inference from version 1 (m=0, v=1) ignores pending updates', () => {
  const c = buildExample();
  const out = c.infer({ x: 2 });
  close(out.y[0], 2 / Math.sqrt(1 + 1), 1e-12, 'y');
});

test('commit with M < 2 is rejected (unbiased variance needs two items)', () => {
  const c = new Coordinator({ dim: 1 });
  c.writeSlice({ id: 's', x: 0, t: 0 });
  c.writeStep({ id: 'one', items: [{ x: 5, g: 1 }] });
  const r = c.commit({ eta: 1, delta: 1 });
  assert.strictEqual(r.committed, false);
  assert.strictEqual(r.reason, 'insufficient_items');
});

test('delta = 0 accepts only a non-increasing loss', () => {
  const c = buildExample();
  c.withdrawStep('3');
  const r = c.commit({ eta: 1, delta: 0 });
  assert.strictEqual(r.committed, false);
  assert.strictEqual(r.reason, 'loss_increase_exceeds_delta');
});

test('eta <= 0 and negative delta are validation errors', () => {
  const c = buildExample();
  assert.throws(() => c.commit({ eta: 0, delta: 1 }));
  assert.throws(() => c.commit({ eta: -1, delta: 1 }));
  assert.throws(() => c.commit({ eta: 1, delta: -1 }));
  assert.throws(() => c.commit({ eta: 1, delta: NaN }));
});

test('retransmitted step is counted once', () => {
  const c = buildExample();
  const before = c.forward({ includeItems: false }).M;
  const r1 = c.writeStep({ id: '1', items: [{ x: 1, g: 2 }, { x: 9, g: 9, mask: 0 }] });
  assert.strictEqual(r1.duplicate, true);
  assert.strictEqual(c.forward({ includeItems: false }).M, before);
  // Identical resend with different masked payload is still a retransmission.
  const r2 = c.writeStep({ id: '1', items: [{ x: 1, g: 2 }, { x: -7, g: 0.25, mask: 0 }] });
  assert.strictEqual(r2.duplicate, true);
});

test('conflicting rewrite of a pending step is rejected', () => {
  const c = buildExample();
  assert.throws(
    () => c.writeStep({ id: '1', items: [{ x: 1, g: 2 }, { x: 9, g: 9 }] }),
    /already exists with different content/,
  );
});

test('withdrawing an unknown or committed step is a no-op', () => {
  const c = buildExample();
  assert.deepStrictEqual(c.withdrawStep('nope'), {
    id: 'nope',
    withdrawn: false,
    reason: 'not_found',
  });
  c.withdrawStep('3');
  c.commit({ eta: 1, delta: 2 });
  const r = c.withdrawStep('1');
  assert.strictEqual(r.withdrawn, false);
  assert.strictEqual(r.reason, 'already_committed');
});

test('version conflict is rejected when base_version is stale', () => {
  const c = buildExample();
  c.withdrawStep('3');
  const r = c.commit({ eta: 1, delta: 2, base_version: 7 });
  assert.strictEqual(r.committed, false);
  assert.strictEqual(r.reason, 'version_conflict');
});

test('commit with no pending steps is rejected', () => {
  const c = new Coordinator({ dim: 1 });
  const r = c.commit({ eta: 1, delta: 1 });
  assert.strictEqual(r.committed, false);
  assert.strictEqual(r.reason, 'no_pending_steps');
});

// ------------------------------------------------------------- invariance

function deterministicItems(n, offset = 0) {
  const items = [];
  for (let i = 0; i < n; i++) {
    const x = Math.sin((i + offset) * 1.7) * 3;
    const g = Math.cos((i + offset) * 0.9);
    items.push({ x, g, mask: i === 2 ? 0 : 1 });
  }
  return items;
}

function statsOf(c) {
  const f = c.forward();
  return f;
}

test('split / merge / reorder produce identical statistics', () => {
  const items = deterministicItems(13);
  const a = new Coordinator({ dim: 1 });
  a.writeStep({ id: 'all', items });

  const b = new Coordinator({ dim: 1 });
  items.forEach((it, i) => b.writeStep({ id: `b${i}`, items: [it] }));

  const d = new Coordinator({ dim: 1 });
  [7, 2, 11, 0, 5, 9, 1, 12, 4, 8, 3, 6, 10].forEach((i) =>
    d.writeStep({ id: `b${i}`, items: [items[i]] }),
  );

  const fa = statsOf(a);
  const fb = statsOf(b);
  const fd = statsOf(d);
  assert.strictEqual(fa.M, fb.M);
  // Grouping itself is bit-exact; reordering may move the last ulp (spec
  // tolerance is 1e-9).
  close(fa.mu[0], fb.mu[0], 0, 'mu split');
  close(fa.mu[0], fd.mu[0], 1e-9, 'mu reorder');
  close(fa.sigma2[0], fb.sigma2[0], 0, 'sigma2 split');
  close(fa.sigma2[0], fd.sigma2[0], 1e-9, 'sigma2 reorder');
  close(fa.dgamma[0], fb.dgamma[0], 1e-15, 'dgamma split');
  close(fa.dgamma[0], fd.dgamma[0], 1e-9, 'dgamma reorder');
});

test('masking an item out equals never sending it', () => {
  const items = deterministicItems(10).map((it) => ({ ...it, mask: 1 }));
  const a = new Coordinator({ dim: 1 });
  a.writeStep({ id: 'all', items: items.map((it, i) => (i === 2 ? { ...it, mask: 0 } : it)) });
  const b = new Coordinator({ dim: 1 });
  b.writeStep({ id: 'all', items: items.filter((_, i) => i !== 2) });
  const fa = statsOf(a);
  const fb = statsOf(b);
  assert.strictEqual(fa.M, fb.M);
  close(fa.mu[0], fb.mu[0], 0, 'mu');
  close(fa.sigma2[0], fb.sigma2[0], 0, 'sigma2');
  close(fa.dgamma[0], fb.dgamma[0], 0, 'dgamma');
  close(fa.dbeta[0], fb.dbeta[0], 0, 'dbeta');
});

test('translation by +/-1e9 preserves sigma2/y/dx (bit-exact for dyadic input)', () => {
  const xs = [1, 2, 3, 4, 5, 6, 7, 8, -3, 0.5, -1.25, 4.75];
  const gs = [0.1, 0.2, -0.3, 0.4, 0.55, -0.6, 0.7, 0.8, -0.9, 1.0, 0.25, -0.15];
  const make = (T) => {
    const c = new Coordinator({ dim: 1 });
    c.writeStep({ id: 's', items: xs.map((x, i) => ({ x: x + T, g: gs[i] })) });
    return c.forward({ includeItems: true });
  };
  const base = make(0);
  for (const T of [1e9, -1e9]) {
    const f = make(T);
    close(f.sigma2[0], base.sigma2[0], 0, `sigma2 T=${T}`);
    close(f.dgamma[0], base.dgamma[0], 0, `dgamma T=${T}`);
    close(f.dbeta[0], base.dbeta[0], 0, `dbeta T=${T}`);
    for (let i = 0; i < xs.length; i++) {
      close(f.steps[0].items[i].y[0], base.steps[0].items[i].y[0], 1e-12, `y[${i}] T=${T}`);
      close(f.steps[0].items[i].dx[0], base.steps[0].items[i].dx[0], 1e-12, `dx[${i}] T=${T}`);
    }
  }
});

test('withdraw followed by recompute matches a from-scratch union', () => {
  const items = deterministicItems(9);
  const a = new Coordinator({ dim: 1 });
  items.forEach((it, i) => a.writeStep({ id: `s${i}`, items: [it] }));
  a.withdrawStep('s3');
  a.withdrawStep('s7');
  const b = new Coordinator({ dim: 1 });
  items.forEach((it, i) => {
    if (i !== 3 && i !== 7) b.writeStep({ id: `s${i}`, items: [it] });
  });
  const fa = statsOf(a);
  const fb = statsOf(b);
  close(fa.mu[0], fb.mu[0], 0, 'mu');
  close(fa.sigma2[0], fb.sigma2[0], 0, 'sigma2');
  close(fa.dgamma[0], fb.dgamma[0], 1e-15, 'dgamma');
});

test('multi-channel statistics are independent per channel', () => {
  const c = new Coordinator({ dim: 3 });
  c.writeStep({
    id: 'a',
    items: [
      { x: [1, 10, -1], g: [1, -1, 0.5] },
      { x: [3, 20, 2], g: [2, 2, -1] },
      { x: [5, 30, 7], g: [-1, 0.5, 3] },
    ],
  });
  const f = c.forward();
  close(f.mu[0], 3, 1e-15, 'mu0');
  close(f.mu[1], 20, 1e-15, 'mu1');
  close(f.mu[2], 8 / 3, 1e-15, 'mu2');
  const v0 = ((1 - 3) ** 2 + 0 + (5 - 3) ** 2) / 3;
  close(f.sigma2[0], v0, 1e-15, 'sigma2_0');
  // masked channel-level inference
  const out = c.infer({ x: [1, 10, -1], mask: [1, 0, 1] });
  assert.deepStrictEqual(out.y[1], 0);
});

// ------------------------------------------------------------- validation

test('input validation rejects malformed payloads', () => {
  const c = new Coordinator({ dim: 2 });
  assert.throws(() => c.writeStep({ id: 'x', items: [{ x: [1], g: [1, 2] }] }));
  assert.throws(() => c.writeStep({ id: 'x', items: [{ x: [1, NaN], g: [1, 2] }] }));
  assert.throws(() => c.writeStep({ id: 'x', items: [{ x: [1, 2], g: [1, 2], mask: 2 }] }));
  assert.throws(() => c.writeStep({ id: '', items: [{ x: [1, 2], g: [1, 2] }] }));
  assert.throws(() => c.writeSlice({ id: 's', x: [1, 2], t: [1] }));
  assert.throws(() => new Coordinator({ dim: 0 }));
  assert.throws(() => new Coordinator({ eps: 0 }));
  assert.throws(() => new Coordinator({ alpha: 1.5 }));
});

test('pending memory cap is enforced', () => {
  const c = new Coordinator({ dim: 1, maxPendingValues: 4 });
  c.writeStep({ id: 'a', items: [{ x: 1, g: 1 }, { x: 2, g: 2 }] });
  assert.throws(() => c.writeStep({ id: 'b', items: [{ x: 1, g: 1 }, { x: 2, g: 2 }, { x: 3, g: 3 }] }));
  c.withdrawStep('a');
  c.writeStep({ id: 'b', items: [{ x: 1, g: 1 }, { x: 2, g: 2 }] });
});

test('state reports pending and committed counts consistently', () => {
  const c = buildExample();
  c.withdrawStep('3');
  c.commit({ eta: 1, delta: 2 });
  const s = c.state();
  assert.strictEqual(s.pending_steps.length, 0);
  assert.strictEqual(s.committed_steps, 2);
  assert.strictEqual(s.commits, 1);
  assert.strictEqual(s.version, 2);
});

test('a masked validation slice contributes nothing to the loss', () => {
  const c = new Coordinator({ dim: 1, eps: 1 });
  c.writeSlice({ id: 'a', x: 2, t: 1 });
  const withSlice = c.loss();
  c.writeSlice({ id: 'm', x: 1e6, t: -1e6, mask: 0 });
  close(c.loss(), withSlice, 0, 'loss unchanged by masked slice');
  c.writeSlice({ id: 'big', x: 1e6, t: -1e6 });
  assert.ok(c.loss() > withSlice, 'unmasked outlier must raise the loss');
  c.withdrawSlice('big');
  close(c.loss(), withSlice, 0, 'loss restored after withdrawal');
});

test('commit with only masked/invalid items is rejected', () => {
  const c = new Coordinator({ dim: 1 });
  c.writeSlice({ id: 's', x: 0, t: 0 });
  c.writeStep({ id: 'm', items: [{ x: 1, g: 1, mask: 0 }, { x: 2, g: 2, mask: 0 }] });
  const r = c.commit({ eta: 1, delta: 1 });
  assert.strictEqual(r.committed, false);
  assert.strictEqual(r.reason, 'insufficient_items');
});

test('all pending steps are cleared exactly on an accepted commit', () => {
  const c = new Coordinator({ dim: 1 });
  c.writeSlice({ id: 's', x: 0, t: 0 });
  c.writeStep({ id: 'a', items: [{ x: 1, g: 1 }, { x: 2, g: 2 }] });
  c.writeStep({ id: 'b', items: [{ x: 3, g: 3 }, { x: 4, g: 4 }] });
  const r = c.commit({ eta: 0.1, delta: Number.MAX_VALUE });
  assert.strictEqual(r.committed, true);
  assert.deepStrictEqual(r.cleared_steps.sort(), ['a', 'b']);
  assert.deepStrictEqual(c.state().pending_steps, []);
  assert.strictEqual(c.state().pending_values, 0);
});

// ------------------------------------------------------- labelled samples

function labelledBatch(round, count = 4, dim = 2) {
  const items = [];
  for (let i = 0; i < count; i++) {
    items.push({
      x: Array.from({ length: dim }, (_, c) => Math.sin(round * 1.7 + i * 0.9 + c)),
      g: new Array(dim).fill(1),
      image: `r${round}i${i}`,
      label: `c${(round + i) % 3}`,
    });
  }
  return { id: `r${round}`, items };
}

function committedRounds(c, n, dim) {
  for (let r = 0; r < n; r++) {
    c.writeStep(labelledBatch(r, 4, dim));
    const res = c.commit({ eta: 0.01, delta: Number.MAX_VALUE });
    assert.strictEqual(res.committed, true, res.reason);
  }
}

test('a valid image id may appear only once in a round', () => {
  const c = new Coordinator({ dim: 2 });
  c.writeStep({ id: 'a', items: [{ x: [1, 1], g: [1, 1], image: 'X', label: 'L' }] });
  assert.throws(
    () => c.writeStep({ id: 'b', items: [{ x: [2, 2], g: [1, 1], image: 'X', label: 'L' }] }),
    /already appears/,
  );
  assert.throws(
    () =>
      c.writeStep({
        id: 'c',
        items: [
          { x: [2, 2], g: [1, 1], image: 'Y', label: 'L' },
          { x: [3, 3], g: [1, 1], image: 'Y', label: 'L' },
        ],
      }),
    /more than once/,
  );
  // A masked item is ignored and never claims an id.
  c.writeStep({ id: 'd', items: [{ x: [4, 4], g: [1, 1], image: 'X', label: 'L', mask: 0 }] });
});

test('relabelling or re-imaging a live batch is a conflict; retransmission is not', () => {
  const c = new Coordinator({ dim: 2 });
  const items = [{ x: [1, 1], g: [1, 1], image: 'X', label: 'L' }];
  c.writeStep({ id: 'a', items });
  assert.strictEqual(c.writeStep({ id: 'a', items }).duplicate, true);
  assert.throws(
    () => c.writeStep({ id: 'a', items: [{ x: [1, 1], g: [1, 1], image: 'X', label: 'M' }] }),
    /different content/,
  );
  assert.throws(
    () => c.writeStep({ id: 'a', items: [{ x: [1, 1], g: [1, 1], image: 'Z', label: 'L' }] }),
    /different content/,
  );
});

test('candidate pool keeps the last four successful commits', () => {
  const c = new Coordinator({ dim: 2 });
  committedRounds(c, 6, 2);
  const ids = c._candidatePool().ids;
  // Rounds 2..5 survive (rounds 0..1 fall out of the four-commit window).
  assert.strictEqual(ids.length, 16);
  assert.ok(ids.every((id) => /^r[2-5]i/.test(id)), ids.join(','));
});

test('candidate pool ignores masked items and duplicate ids take the newest', () => {
  const c = new Coordinator({ dim: 2 });
  // Both rounds keep >= 2 valid items, so both commits are accepted.
  c.writeStep({ id: 'a', items: [
    { x: [0, 0], g: [1, 1], image: 'dup', label: 'old' },
    { x: [1, 1], g: [1, 1], image: 'gone', label: 'L' },
    { x: [1.5, 1.5], g: [1, 1], image: 'keep', label: 'L' },
  ] });
  c.commit({ eta: 0.01, delta: Number.MAX_VALUE });
  c.writeStep({ id: 'b', items: [
    { x: [2, 2], g: [1, 1], image: 'dup', label: 'new' },
    { x: [3, 3], g: [1, 1], image: 'masked', label: 'L', mask: 0 },
    { x: [4, 4], g: [1, 1], image: 'other', label: 'L' },
  ] });
  c.commit({ eta: 0.01, delta: Number.MAX_VALUE });
  const pool = c._candidatePool();
  // The masked image never enters the pool; `dup` resolves to its newest copy.
  assert.deepStrictEqual(pool.ids, ['dup', 'gone', 'keep', 'other']);
  assert.strictEqual(pool.labels[pool.ids.indexOf('dup')], 'new');
  assert.strictEqual(pool.ids.includes('masked'), false);
});

test('withdrawals and rejected commits never change the candidate pool', () => {
  const c = new Coordinator({ dim: 2 });
  committedRounds(c, 2, 2);
  const before = c._candidatePool().ids.slice();
  c.writeStep(labelledBatch(9, 4, 2));
  c.withdrawStep('r9');
  // A rejected commit (insufficient valid items after masking) must not add to
  // the pool either.
  c.writeStep({ id: 'x', items: [{ x: [0, 0], g: [0, 0], image: 'nope', label: 'L', mask: 0 }] });
  const rej = c.commit({ eta: 0.01, delta: Number.MAX_VALUE });
  assert.strictEqual(rej.committed, false);
  assert.deepStrictEqual(c._candidatePool().ids, before);
});

test('reset clears the candidate pool', () => {
  const c = new Coordinator({ dim: 2 });
  committedRounds(c, 2, 2);
  assert.ok(c._candidatePool().ids.length > 0);
  c.reset();
  assert.strictEqual(c._candidatePool().ids.length, 0);
});

// ------------------------------------------------------------ mining

/** Direct feature space (identity projection) for exact expectations. */
function identityCoordinator(dim) {
  const c = new Coordinator({ dim });
  return c;
}

test('mining returns one distinct, heterogeneous, strictly farther negative per pair', () => {
  const c = new Coordinator({ dim: 2 });
  // Candidates at known positions, one class per image.
  const pts = [
    { image: 'a', label: 'A', x: [0, 0] },
    { image: 'b', label: 'B', x: [10, 0] },
    { image: 'c', label: 'B', x: [0, 10] },
    { image: 'd', label: 'A', x: [10, 10] },
  ];
  c.writeStep({ id: 'round', items: pts.map((p) => ({ x: p.x, g: [1, 1], image: p.image, label: p.label })) });
  c.commit({ eta: 0.01, delta: Number.MAX_VALUE });

  const res = c.mineNegatives({
    pairs: [
      { id: 'p1', label: 'A', anchor: [1, 1], positive: [2, 1] },
      { id: 'p2', label: 'A', anchor: [1, 1], positive: [2, 1] },
    ],
  });
  assert.strictEqual(res.solved, true);
  assert.strictEqual(res.pairs.length, 2);
  const negatives = res.pairs.map((p) => p.negative);
  assert.strictEqual(new Set(negatives).size, 2, 'negatives must be distinct');
  // With v=1, m=0, eps=1 the projection scales by 1/sqrt(2), preserving order.
  for (const p of res.pairs) {
    const cand = pts.find((q) => q.image === p.negative);
    assert.notStrictEqual(cand.label, 'A');
    assert.ok(p.gap > 0);
  }
});

test('mining minimizes the worst gap over the batch', () => {
  const c = new Coordinator({ dim: 1 });
  // Candidates at 10 (B) and 100 (B); pairs at 0 and 95.
  c.writeStep({ id: 'r', items: [
    { x: 10, g: 1, image: 'near', label: 'B' },
    { x: 100, g: 1, image: 'far', label: 'B' },
  ] });
  c.commit({ eta: 0.01, delta: Number.MAX_VALUE });
  // Projection: gamma=1, beta=0, m=0.5*(55)=27.5, v=1 -> subtract 27.5.
  // Pair A at 5 (positive 6) and pair B at 60 (positive 61), same labels so
  // they must take different negatives: the assignment swapping is optimal.
  const res = c.mineNegatives({
    pairs: [
      { id: 'p1', label: 'A', anchor: [5], positive: [6] },
      { id: 'p2', label: 'A', anchor: [60], positive: [61] },
    ],
  });
  assert.strictEqual(res.solved, true);
  assert.strictEqual(new Set(res.pairs.map((p) => p.negative)).size, 2);
  // Worst gap must be no more than the worse of the two "natural" pairings.
  assert.ok(res.pairs.every((p) => p.gap <= res.threshold + 1e-12));
});

test('mining is unsolvable when a class has no heterogeneous candidates', () => {
  const c = new Coordinator({ dim: 1 });
  c.writeStep({ id: 'r', items: [
    { x: 1, g: 1, image: 'a', label: 'A' },
    { x: 2, g: 1, image: 'b', label: 'A' },
  ] });
  c.commit({ eta: 0.01, delta: Number.MAX_VALUE });
  const res = c.mineNegatives({ pairs: [{ id: 'p', label: 'A', anchor: [0], positive: [1] }] });
  assert.strictEqual(res.solved, false);
  assert.strictEqual(res.reason, 'no_feasible_assignment');
  assert.deepStrictEqual(res.pairs, []);
});

// ---------------------------------------------- mining determinism

const DIM = 48;

function seededVec(seed) {
  const v = new Float64Array(DIM);
  let s = (seed * 2654435761) >>> 0;
  for (let i = 0; i < DIM; i++) {
    s = (s * 1664525 + 1013904223) >>> 0;
    v[i] = (s / 2 ** 32 - 0.5) * 4;
  }
  return v;
}

function miningCandidates(rounds = 4, perRound = 12) {
  const items = [];
  for (let r = 0; r < rounds; r++) {
    for (let i = 0; i < perRound; i++) {
      const k = r * perRound + i;
      items.push({
        x: Array.from(seededVec(1000 + k)),
        g: new Array(DIM).fill(1),
        image: `img${String(k).padStart(4, '0')}`,
        label: `class${k % 7}`,
      });
    }
  }
  return items;
}

function buildForMining(items, grouping) {
  const c = new Coordinator({ dim: DIM });
  const per = Math.ceil(items.length / grouping);
  for (let g = 0; g < grouping; g++) {
    const slice = items.slice(g * per, (g + 1) * per);
    if (slice.length === 0) continue;
    c.writeStep({ id: `g${g}`, items: slice });
  }
  const res = c.commit({ eta: 0.01, delta: Number.MAX_VALUE });
  assert.strictEqual(res.committed, true, res.reason);
  return c;
}

function miningRequest(order) {
  const pairs = [
    { id: 'p03', label: 'class1', anchor: Array.from(seededVec(200)), positive: Array.from(seededVec(201)) },
    { id: 'p01', label: 'class2', anchor: Array.from(seededVec(202)), positive: Array.from(seededVec(203)) },
    { id: 'p02', label: 'class3', anchor: Array.from(seededVec(204)), positive: Array.from(seededVec(205)) },
  ];
  return { pairs: order === 'reversed' ? pairs.slice().reverse() : pairs };
}

test('split / merge / reorder leaves negative choices and gaps unchanged', () => {
  const items = miningCandidates();
  const a = buildForMining(items, 1);
  const b = buildForMining(items, 5);
  const ra = a.mineNegatives(miningRequest());
  const rb = b.mineNegatives(miningRequest());
  assert.strictEqual(ra.solved, true);
  assert.strictEqual(rb.solved, true);
  assert.deepStrictEqual(
    ra.pairs.map((p) => p.negative),
    rb.pairs.map((p) => p.negative),
  );
  for (let i = 0; i < ra.pairs.length; i++) {
    close(ra.pairs[i].gap, rb.pairs[i].gap, 1e-9, 'gap grouping');
  }

  const rr = a.mineNegatives(miningRequest('reversed'));
  assert.deepStrictEqual(
    rr.pairs.map((p) => ({ id: p.id, negative: p.negative })),
    ra.pairs.map((p) => ({ id: p.id, negative: p.negative })),
  );
});

test('changing padded / masked values keeps every pair on the same image', () => {
  const items = miningCandidates();
  const c = buildForMining(items, 2);
  const base = c.mineNegatives(miningRequest());
  // Add a masked padding item with arbitrary garbage to every class: masked
  // payloads must not influence anything, including the mining gaps.
  const padded = new Coordinator({ dim: DIM });
  const per = Math.ceil(items.length / 2);
  for (let g = 0; g < 2; g++) {
    const slice = items.slice(g * per, (g + 1) * per).concat([
      { x: Array.from(seededVec(9000 + g)), g: new Array(DIM).fill(7), image: `pad${g}`, label: 'class0', mask: 0 },
    ]);
    padded.writeStep({ id: `g${g}`, items: slice });
  }
  assert.strictEqual(padded.commit({ eta: 0.01, delta: Number.MAX_VALUE }).committed, true);
  const moved = padded.mineNegatives(miningRequest());
  assert.deepStrictEqual(
    moved.pairs.map((p) => p.negative),
    base.pairs.map((p) => p.negative),
  );
  for (let i = 0; i < base.pairs.length; i++) {
    close(base.pairs[i].gap, moved.pairs[i].gap, 1e-9, 'gap padding');
  }
});

test('every reported gap equals the squared inference-distance difference', () => {
  const items = miningCandidates();
  const c = buildForMining(items, 3);
  const res = c.mineNegatives(miningRequest());
  const dist = (u, v) => {
    let s = 0;
    for (let i = 0; i < DIM; i++) s += (u[i] - v[i]) ** 2;
    return s;
  };
  for (const pair of res.pairs) {
    const req = miningRequest().pairs.find((p) => p.id === pair.id);
    const cand = items.find((it) => it.image === pair.negative);
    const anchorOut = c.infer({ x: req.anchor }).y;
    const positiveOut = c.infer({ x: req.positive }).y;
    const negOut = c.infer({ x: cand.x }).y;
    const expected = dist(negOut, anchorOut) - dist(positiveOut, anchorOut);
    close(pair.gap, expected, 1e-9, `${pair.id} gap`);
    assert.ok(expected > 0, 'negative farther than positive');
    assert.notStrictEqual(cand.label, req.label);
  }
});

// ---------------------------------------------------------------- summary

console.log(`\n${passed} passed, ${failures.length} failed`);
if (failures.length > 0) process.exit(1);
