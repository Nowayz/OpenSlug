/**
 * Exact byte-oriented LZ77 compressor for `.slug` v7.6 binary files (`COMP` chunks).
 *
 * Emits streams 100% compatible with both `decompressSlugBlock` and Terathon's
 * native `SlugVulkan.exe` decompressor (`0x14005c9a0`):
 * - `code 0` (0x00..0x1F): literal run 1..32
 * - `code 1` (0x20 / 0x21): long literal run 33..288 (1B) or 289..65824 (2B BE)
 * - `code 2` (0x40..0x5F): match len 4..35, dist 1..256 (1B)
 * - `code 3` (0x60 / 0x61): match len 36..291 (1B) or 292..65827 (2B BE), dist 1..256 (1B)
 * - `code 4` (0x80..0x9F): match len 4..35, dist 1..65536 (2B BE)
 * - `code 5` (0xA0 / 0xA1): match len 36..291 (1B) or 292..65827 (2B BE), dist 1..65536 (2B BE)
 * - `0xFF` / `code >= 6` terminator handled cleanly; stream size exact.
 */

const HASH_BITS = 15;
const HASH_SIZE = 1 << HASH_BITS;
const HASH_MASK = HASH_SIZE - 1;
const MAX_DIST = 65536;
const MAX_MATCH_LEN = 65827; // 0x10123
const MAX_LIT_LEN = 65824;   // 0x10120
const MAX_CHAIN = 24;

function hash4(src: Uint8Array, pos: number): number {
  const v =
    (src[pos] |
      (src[pos + 1] << 8) |
      (src[pos + 2] << 16) |
      (src[pos + 3] << 24)) >>>
    0;
  return (Math.imul(v, 0x9e3779b1) >>> (32 - HASH_BITS)) & HASH_MASK;
}

class ByteWriter {
  private buf: Uint8Array;
  private len = 0;

  constructor(initialCap: number) {
    this.buf = new Uint8Array(Math.max(256, initialCap));
  }

  private ensure(extra: number): void {
    const need = this.len + extra;
    if (need <= this.buf.length) return;
    let next = this.buf.length * 2;
    while (next < need) next *= 2;
    const grown = new Uint8Array(next);
    grown.set(this.buf.subarray(0, this.len));
    this.buf = grown;
  }

  pushByte(b: number): void {
    this.ensure(1);
    this.buf[this.len++] = b & 0xff;
  }

  pushSlice(src: Uint8Array, start: number, count: number): void {
    this.ensure(count);
    this.buf.set(src.subarray(start, start + count), this.len);
    this.len += count;
  }

  finish(): Uint8Array {
    return this.buf.slice(0, this.len);
  }
}

function emitLiterals(out: ByteWriter, src: Uint8Array, start: number, count: number): void {
  let pos = start;
  let rem = count;
  while (rem > 0) {
    const chunk = rem > MAX_LIT_LEN ? MAX_LIT_LEN : rem;
    if (chunk <= 32) {
      out.pushByte(chunk - 1);
    } else if (chunk <= 288) {
      out.pushByte(0x20);
      out.pushByte(chunk - 0x21);
    } else {
      const n = chunk - 0x121;
      out.pushByte(0x21);
      out.pushByte((n >>> 8) & 0xff);
      out.pushByte(n & 0xff);
    }
    out.pushSlice(src, pos, chunk);
    pos += chunk;
    rem -= chunk;
  }
}

function emitMatch(out: ByteWriter, len: number, dist: number): void {
  const d = dist - 1;
  if (dist <= 256) {
    if (len <= 35) {
      out.pushByte(0x40 | (len - 4));
      out.pushByte(d);
    } else if (len <= 291) {
      out.pushByte(0x60);
      out.pushByte(len - 0x24);
      out.pushByte(d);
    } else {
      const n = len - 0x124;
      out.pushByte(0x61);
      out.pushByte((n >>> 8) & 0xff);
      out.pushByte(n & 0xff);
      out.pushByte(d);
    }
  } else {
    if (len <= 35) {
      out.pushByte(0x80 | (len - 4));
      out.pushByte((d >>> 8) & 0xff);
      out.pushByte(d & 0xff);
    } else if (len <= 291) {
      out.pushByte(0xa0);
      out.pushByte(len - 0x24);
      out.pushByte((d >>> 8) & 0xff);
      out.pushByte(d & 0xff);
    } else {
      const n = len - 0x124;
      out.pushByte(0xa1);
      out.pushByte((n >>> 8) & 0xff);
      out.pushByte(n & 0xff);
      out.pushByte((d >>> 8) & 0xff);
      out.pushByte(d & 0xff);
    }
  }
}

/**
 * Compress a raw byte buffer into a `.slug` v7.6 `'COMP'` LZ77 stream.
 * Includes trailing `0xC0` end-of-stream marker when `appendTerminator` is true
 * (safe for both size-bounded and sentinel-terminated decoders).
 */
export function compressSlugBlock(src: Uint8Array, appendTerminator = false): Uint8Array {
  const n = src.length;
  const out = new ByteWriter(Math.max(256, n >>> 1));
  if (n === 0) {
    if (appendTerminator) out.pushByte(0xc0);
    return out.finish();
  }
  if (n < 8) {
    emitLiterals(out, src, 0, n);
    if (appendTerminator) out.pushByte(0xc0);
    return out.finish();
  }

  const head = new Int32Array(HASH_SIZE).fill(-1);
  const prev = new Int32Array(n).fill(-1);

  let pos = 0;
  let litStart = 0;

  while (pos < n) {
    let bestLen = 0;
    let bestDist = 0;

    if (pos + 4 <= n) {
      const h = hash4(src, pos);
      let cand = head[h];
      prev[pos] = cand;
      head[h] = pos;

      const minPos = pos - MAX_DIST;
      const maxLen = Math.min(MAX_MATCH_LEN, n - pos);
      const b0 = src[pos];
      const b1 = src[pos + 1];
      const b2 = src[pos + 2];
      const b3 = src[pos + 3];

      let steps = 0;
      while (cand >= minPos && cand >= 0 && steps < MAX_CHAIN) {
        steps++;
        // Quick 4-byte + bestLen-tail check
        if (
          src[cand] === b0 &&
          src[cand + 1] === b1 &&
          src[cand + 2] === b2 &&
          src[cand + 3] === b3 &&
          (bestLen < 4 || src[cand + bestLen] === src[pos + bestLen])
        ) {
          let mlen = 4;
          while (mlen < maxLen && src[cand + mlen] === src[pos + mlen]) {
            mlen++;
          }
          const dist = pos - cand;
          // Prefer match if strictly longer, or same length with 1-byte dist instead of 2-byte
          if (
            mlen > bestLen ||
            (mlen === bestLen && dist <= 256 && bestDist > 256)
          ) {
            bestLen = mlen;
            bestDist = dist;
            if (bestLen >= maxLen || bestLen >= 256) break;
          }
        }
        cand = prev[cand];
      }
    }

    // Require >= 4 bytes (or >= 5 when 2-byte distance so encoding saves bytes!)
    const minUseful = bestDist <= 256 ? 4 : 5;
    if (bestLen >= minUseful) {
      if (pos > litStart) {
        emitLiterals(out, src, litStart, pos - litStart);
      }
      emitMatch(out, bestLen, bestDist);

      // Insert skipped positions into hash chains (capped for long RLE runs so O(n) stays fast!)
      const insertEnd = Math.min(pos + bestLen, n - 3);
      const insertLimit = Math.min(insertEnd, pos + 64);
      for (let p = pos + 1; p < insertLimit; p++) {
        const h = hash4(src, p);
        prev[p] = head[h];
        head[h] = p;
      }
      pos += bestLen;
      litStart = pos;
    } else {
      pos++;
    }
  }

  if (n > litStart) {
    emitLiterals(out, src, litStart, n - litStart);
  }
  if (appendTerminator) {
    out.pushByte(0xc0);
  }
  return out.finish();
}
