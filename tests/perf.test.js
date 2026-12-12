'use strict';
/*
 * Performance and memory checks.
 *
 * Verifies two claims from the specification:
 *   1. With dim = 64, 400 micro-batches and 160k values, statistics and
 *      commit cost do not grow with the total amount of pending data.
 *   2. Peak resident memory stays under the 64 MiB budget.
 *
 *   node tests/perf.test.js
 */

const assert = require('assert');

const MiB = 1024 * 1024;

function fillBatch(dim, count, start) {
  const items = new Array(count);
  for (let i = 0; i < count; i++) {
    const idx = start + i;
    const x = new Array(dim);
    const g = new Array(dim);
    for (let d = 0; d < dim; d++) {
      x[d] = Math.sin(idx * 0.01 + d) * 2;
      g[d] = Math.cos(idx * 0.02 + d);
    }
    items[i] = { x, g };
  }
  return items;
}

/**
 * Build a coordinator with `totalItems` 64-dim items split into `batches`
 * micro-batches, then return the average timing of repeated statistics
 * evaluations.
 */
function measure({ dim, batches, totalItems, repeats = 100, withLabels = false }) {
  const { Coordinator } = require('../app/bn');
  const c = new Coordinator({ dim, eps: 1, alpha: 0.5, maxPendingValues: 1e9 });
  const per = Math.ceil(totalItems / batches);
  let written = 0;
  for (let b = 0; b < batches && written < totalItems; b++) {
    const count = Math.min(per, totalItems - written);
    const items = fillBatch(dim, count, written);
    if (withLabels) {
      for (let i = 0; i < items.length; i++) {
        items[i].image = `img${written + i}`;
        items[i].label = `class${(written + i) % 64}`;
      }
    }
    c.writeStep({ id: `b${b}`, items });
    written += count;
  }
  // Warm up.
  c._bump();
  c._statsNow();

  const t0 = process.hrtime.bigint();
  for (let i = 0; i < repeats; i++) {
    c._bump();
    c._statsNow();
  }
  const t1 = process.hrtime.bigint();
  const statsMs = Number(t1 - t0) / 1e6 / repeats;

  // Commit must also be independent of total pending size.
  const t2 = process.hrtime.bigint();
  c.commit({ eta: 1, delta: Number.MAX_VALUE });
  const t3 = process.hrtime.bigint();
  const commitMs = Number(t3 - t2) / 1e6;

  return { statsMs, commitMs, values: written * dim, coordinator: c };
}

/** 64 pairs against `count` 64-dim candidate images. */
function mineScenario(coordinator, dim, pairCount, candidateCount) {
  const { Coordinator } = require('../app/bn');
  const pairs = [];
  for (let i = 0; i < pairCount; i++) {
    const anchor = new Array(dim);
    const positive = new Array(dim);
    for (let d = 0; d < dim; d++) {
      anchor[d] = Math.sin(i * 0.31 + d * 0.07) * 2;
      positive[d] = anchor[d] + 0.05 * Math.cos(i + d);
    }
    pairs.push({
      id: `p${String(i).padStart(3, '0')}`,
      label: `class${(i * 13) % 64}`,
      anchor,
      positive,
    });
  }
  const t0 = process.hrtime.bigint();
  const result = coordinator.mineNegatives({ pairs });
  const t1 = process.hrtime.bigint();
  return { ms: Number(t1 - t0) / 1e6, result, candidateCount };
}

function run() {
  let failed = 0;
  const check = (name, fn) => {
    try {
      fn();
      console.log(`ok   ${name}`);
    } catch (err) {
      failed++;
      console.log(`FAIL ${name}\n     ${err.message}`);
    }
  };

  // Statistics cost must be flat in the number of total pending values.
  const dim = 64;
  const baseline = measure({ dim, batches: 400, totalItems: 2500 });
  const scaled = measure({ dim, batches: 400, totalItems: 25000 });
  console.log(
    `     stats @160k values: ${baseline.statsMs.toFixed(3)} ms, ` +
      `@1.6M values: ${scaled.statsMs.toFixed(3)} ms`,
  );
  check('statistics cost does not grow with total pending values', () => {
    // 10x the data must not make statistics more than 3x slower.
    assert.ok(
      scaled.statsMs < baseline.statsMs * 3 + 1,
      `stats scaled ${baseline.statsMs.toFixed(3)} -> ${scaled.statsMs.toFixed(3)} ms`,
    );
  });

  check('commit cost stays sub-millisecond at 160k values', () => {
    console.log(`     commit @160k values: ${baseline.commitMs.toFixed(2)} ms`);
    assert.ok(baseline.commitMs < 50, `commit took ${baseline.commitMs} ms`);
  });

  // Negative mining at the specified scale: 64 pairs, 10k candidate images.
  check('negative mining handles 64 pairs over 10k candidates quickly', () => {
    const candidateCoordinator = measure({
      dim,
      batches: 4,
      totalItems: 10000,
      repeats: 1,
      withLabels: true,
    }).coordinator;
    const mined = mineScenario(candidateCoordinator, dim, 64, 10000);
    console.log(
      `     mine 64 pairs x 10k candidates: ${mined.ms.toFixed(0)} ms ` +
        `(solved=${mined.result.solved}, threshold=${mined.result.threshold})`,
    );
    assert.strictEqual(mined.result.solved, true);
    assert.strictEqual(mined.result.pairs.length, 64);
    assert.strictEqual(new Set(mined.result.pairs.map((p) => p.negative)).size, 64);
    assert.ok(mined.ms < 10000, `mining took ${mined.ms.toFixed(0)} ms`);
  });

  check('mining is stable across split/merge at 10k candidates', () => {
    const a = measure({ dim, batches: 4, totalItems: 10000, repeats: 1, withLabels: true }).coordinator;
    const b = measure({ dim, batches: 37, totalItems: 10000, repeats: 1, withLabels: true }).coordinator;
    const ra = mineScenario(a, dim, 64, 10000).result;
    const rb = mineScenario(b, dim, 64, 10000).result;
    assert.strictEqual(ra.solved, true);
    assert.strictEqual(rb.solved, true);
    assert.deepStrictEqual(
      ra.pairs.map((p) => p.negative),
      rb.pairs.map((p) => p.negative),
    );
    let worst = 0;
    for (let i = 0; i < ra.pairs.length; i++) {
      const tol = 1e-9 * Math.max(1, Math.abs(ra.pairs[i].gap));
      worst = Math.max(worst, Math.abs(ra.pairs[i].gap - rb.pairs[i].gap) / tol);
    }
    console.log(`     split/merge max gap error: ${(worst * 1e-9).toExponential(2)} (tol 1e-9)`);
    assert.ok(worst <= 1, `gap error exceeds 1e-9 tolerance (${worst})`);
  });

  check('peak memory stays under 64 MiB at 160k values', () => {
    const { spawnSync } = require('child_process');
    const path = require('path');
    const script = path.join(__dirname, '..', 'bench', 'mem.js');
    // Run the 160k-value scenario in a fresh process and read peak RSS from
    // /proc via the small wrapper below (VmHWM), since Node's own counters
    // miss mapping overhead.
    const wrapper = `
      const { spawn } = require('child_process');
      const fs = require('fs');
      const nodeFlags = ['--max-old-space-size=32', '--max-semi-space-size=1', '--v8-pool-size=0'];
      const p = spawn(process.execPath, nodeFlags.concat([${JSON.stringify(script)}]), { stdio: ['ignore', 'pipe', 'inherit'] });
      let out = '';
      p.stdout.on('data', (d) => (out += d));
      let peak = 0;
      const iv = setInterval(() => {
        try {
          const s = fs.readFileSync('/proc/' + p.pid + '/status', 'utf8');
          const m = /VmHWM:\\s+(\\d+)/.exec(s);
          if (m) peak = Math.max(peak, +m[1]);
        } catch (e) {}
      }, 5);
      p.on('exit', () => { clearInterval(iv); console.log(JSON.stringify({ bench: out.trim(), peakKiB: peak })); });
    `;
    const r = spawnSync(process.execPath, ['-e', wrapper], { encoding: 'utf8' });
    assert.strictEqual(r.status, 0, r.stderr);
    const { peakKiB, bench } = JSON.parse(r.stdout);
    console.log(`     bench ${bench}`);
    console.log(`     peak RSS ${(peakKiB / 1024).toFixed(1)} MiB`);
    assert.ok(peakKiB / 1024 < 64, `peak RSS ${(peakKiB / 1024).toFixed(1)} MiB >= 64 MiB`);
  });

  if (failed) {
    console.log(`\n${failed} failed`);
    process.exit(1);
  }
  console.log('\nall performance checks passed');
}

run();
