#!/usr/bin/env bash
# Smoke-test the running service (compose or npm start).
#
#   ./scripts/smoke.sh [base-url]
#
# Exercises the specification's worked example over HTTP and checks the
# expected dx and accepted loss.
set -euo pipefail

BASE="${1:-http://localhost:8080}"
post() { curl -sf -X POST "$BASE$1" -H 'content-type: application/json' -d "$2"; }

echo "health: $(curl -sf "$BASE/healthz")"
post /v1/reset '{}' >/dev/null
post /v1/slices '{"id":"v1","x":2,"t":1}' >/dev/null
post /v1/slices '{"id":"v2","x":0,"t":0}' >/dev/null
post /v1/steps '{"id":"1","items":[{"x":1,"g":2},{"x":9,"g":9,"mask":0}]}' >/dev/null
post /v1/steps '{"id":"2","items":[{"x":3,"g":-1},{"x":5,"g":2}]}' >/dev/null
post /v1/steps '{"id":"3","items":[{"x":1e20,"g":1e20}]}' >/dev/null

node -e '
const r = JSON.parse(process.argv[1]);
if (r.committed !== false) { console.error("expected rejection"); process.exit(1); }
console.log("reject ok:", r.reason);
' "$(post /v1/commit '{"eta":1,"delta":2}')"

curl -sf -X DELETE "$BASE/v1/steps/3" >/dev/null

node -e '
const f = JSON.parse(process.argv[1]);
const dx = f.steps[0].items[0].dx[0];
if (Math.abs(dx - 0.17407765595569785) > 1e-12) { console.error("dx mismatch", dx); process.exit(1); }
if (f.steps[0].items[1].y[0] !== 0 || f.steps[0].items[1].dx[0] !== 0) { console.error("masked output not 0"); process.exit(1); }
console.log("dx =", dx);
' "$(post /v1/forward '{"step_id":"1"}')"

echo "accept ok, loss = $(
  post /v1/commit '{"eta":1,"delta":2}' |
    node -e 'let s="";process.stdin.on("data",d=>s+=d).on("end",()=>{const r=JSON.parse(s);if(r.committed!==true){console.error("expected acceptance",r);process.exit(1);}if(Math.abs(r.loss-1.562202049527641)>1e-6){console.error("loss mismatch",r.loss);process.exit(1);}process.stdout.write(String(r.loss));});'
)"

# Negative mining: commit two rounds of labelled images, then ask for one pair.
post /v1/reset '{}' >/dev/null
post /v1/steps '{
  "id":"lab1",
  "items":[
    {"x":0,"g":1,"image":"a","label":"cat"},
    {"x":10,"g":1,"image":"b","label":"dog"},
    {"x":-10,"g":1,"image":"c","label":"dog"},
    {"x":3,"g":1,"image":"d","label":"cat"}
  ]
}' >/dev/null
node -e '
const r = JSON.parse(process.argv[1]);
if (r.committed !== true) { console.error("labelled commit rejected", r); process.exit(1); }
' "$(post /v1/commit '{"eta":0.01,"delta":1e300}')"

node -e '
const m = JSON.parse(process.argv[1]);
if (m.solved !== true) { console.error("mining unsolvable", m); process.exit(1); }
const p = m.pairs[0];
if (!["b","c"].includes(p.negative)) { console.error("unexpected negative", p); process.exit(1); }
if (!(p.gap > 0)) { console.error("negative not farther than positive", p); process.exit(1); }
console.log("mine ok: pair", p.id, "-> image", p.negative, "gap", p.gap);
' "$(post /v1/mine '{"pairs":[{"id":"p1","label":"cat","anchor":1,"positive":2}]}')"

echo "smoke test passed"
