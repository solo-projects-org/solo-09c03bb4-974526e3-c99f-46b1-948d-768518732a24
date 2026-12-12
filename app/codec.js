'use strict';
/*
 * JSON <-> typed-array helpers for the binary request format.
 *
 * A micro-batch may carry its items either as plain JSON objects
 *   {"items":[{"x":[..],"g":[..],"mask":1}, ...]}
 * or compactly as
 *   {"x": base64LittleEndianFloat64, "g": base64, "masks": base64Uint8,
 *    "count": N}
 * aiming to keep large batches cheap to transfer.
 */

function decodeF64(base64) {
  const buf = Buffer.from(base64, 'base64');
  if (buf.length % 8 !== 0) {
    throw new Error('float64 payload length must be a multiple of 8 bytes');
  }
  // Buffer allocations are not guaranteed 8-byte aligned, so copy only when
  // the bytes cannot be viewed as Float64 in place.
  if (buf.byteOffset % 8 === 0) {
    return new Float64Array(buf.buffer, buf.byteOffset, buf.length / 8);
  }
  const ab = new ArrayBuffer(buf.length);
  new Uint8Array(ab).set(buf);
  return new Float64Array(ab);
}

function decodeU8(base64) {
  const buf = Buffer.from(base64, 'base64');
  const ab = new ArrayBuffer(buf.length);
  const out = new Uint8Array(ab);
  out.set(buf);
  return out;
}

function encodeF64(arr) {
  return Buffer.from(arr.buffer, arr.byteOffset, arr.byteLength).toString('base64');
}

function encodeU8(arr) {
  return Buffer.from(arr.buffer, arr.byteOffset, arr.byteLength).toString('base64');
}

module.exports = { decodeF64, decodeU8, encodeF64, encodeU8 };
