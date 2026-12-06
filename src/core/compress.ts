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
const PREV_MASK = MAX_DIST - 1;
const MAX_MATCH_LEN = 65827; // 0x10123
const MAX_LIT_LEN = 65824;   // 0x10120
const MAX_CHAIN = 24;

// Reusable fixed-size hash-chain scratch buffers (synchronous, non-reentrant).
// `head` stores `pos + _epoch` so clearing between calls is O(1) until 31-bit wrap.
// `prev` is a 65536-entry ring buffer indexed by `pos & 0xFFFF`, keeping working set in L2 cache.
const _head = new Int32Array(HASH_SIZE);
const _prev = new Int32Array(MAX_DIST);
let _epoch = 1;

/**
 * Compress a raw byte buffer into a `.slug` v7.6 `'COMP'` LZ77 stream.
 * Includes trailing `0xC0` end-of-stream marker when `appendTerminator` is true
 * (safe for both size-bounded and sentinel-terminated decoders).
 */
export function compressSlugBlock(src: Uint8Array, appendTerminator = false): Uint8Array {
  const n = src.length;
  if (n === 0) {
    return appendTerminator ? new Uint8Array([0xc0]) : new Uint8Array(0);
  }
  if (n < 8) {
    const out = new Uint8Array(1 + n + (appendTerminator ? 1 : 0));
    out[0] = n - 1;
    for (let i = 0; i < n; i++) out[1 + i] = src[i];
    if (appendTerminator) out[1 + n] = 0xc0;
    return out;
  }

  let outCap = Math.max(256, (n >>> 1) + 1024);
  let out = new Uint8Array(outCap);
  let op = 0;

  const grow = (extra: number): void => {
    const need = op + extra;
    let next = outCap * 2;
    while (next < need) next *= 2;
    const grown = new Uint8Array(next);
    grown.set(out.subarray(0, op));
    out = grown;
    outCap = next;
  };

  const emitLiterals = (start: number, count: number): void => {
    let lp = start;
    let rem = count;
    while (rem > 0) {
      const chunk = rem > MAX_LIT_LEN ? MAX_LIT_LEN : rem;
      if (op + chunk + 3 > outCap) grow(chunk + 3);
      if (chunk <= 32) {
        out[op++] = chunk - 1;
        const end = lp + chunk;
        const end4 = end - 3;
        while (lp < end4) {
          out[op] = src[lp];
          out[op + 1] = src[lp + 1];
          out[op + 2] = src[lp + 2];
          out[op + 3] = src[lp + 3];
          op += 4;
          lp += 4;
        }
        while (lp < end) out[op++] = src[lp++];
      } else {
        if (chunk <= 288) {
          out[op++] = 0x20;
          out[op++] = chunk - 0x21;
        } else {
          const m = chunk - 0x121;
          out[op++] = 0x21;
          out[op++] = (m >>> 8) & 0xff;
          out[op++] = m & 0xff;
        }
        out.set(src.subarray(lp, lp + chunk), op);
        op += chunk;
        lp += chunk;
      }
      rem -= chunk;
    }
  };

  // Advance O(1) epoch so stale entries from previous calls fall below `epoch`
  if (_epoch + n + 2 > 0x7fffffff) {
    _head.fill(0);
    _epoch = 1;
  }
  const epoch = _epoch;
  _epoch = epoch + n + 1;

  const head = _head;
  const prev = _prev;
  const srcView = new DataView(src.buffer, src.byteOffset, src.byteLength);
  const nMinus3 = n - 3;

  let pos = 0;
  let litStart = 0;

  while (pos < n) {
    let bestLen = 0;
    let bestDist = 0;

    if (pos < nMinus3) {
      const v4 = srcView.getUint32(pos, true);
      const h = (Math.imul(v4, 0x9e3779b1) >>> (32 - HASH_BITS)) & HASH_MASK;

      let cand = head[h] - epoch;
      prev[pos & PREV_MASK] = cand;
      head[h] = pos + epoch;

      if (cand >= 0) {
        const minPos = pos > MAX_DIST ? pos - MAX_DIST : 0;
        const maxLen = n - pos < MAX_MATCH_LEN ? n - pos : MAX_MATCH_LEN;
        const maxLen8 = maxLen - 7;
        const maxLen4 = maxLen - 3;
        let tailByte = src[pos + 3];
        let steps = 0;

        while (cand >= minPos && steps < MAX_CHAIN) {
          steps++;
          // Tail-byte check first when bestLen >= 4 rejects non-improving candidates in 1 load;
          // 32-bit head compare checks the first 4 bytes in a single unboxed load.
          if (
            (bestLen < 4 || src[cand + bestLen] === tailByte) &&
            srcView.getUint32(cand, true) === v4
          ) {
            let mlen = 4;
            while (
              mlen < maxLen8 &&
              srcView.getBigUint64(cand + mlen, true) === srcView.getBigUint64(pos + mlen, true)
            ) {
              mlen += 8;
            }
            if (
              mlen < maxLen4 &&
              srcView.getUint32(cand + mlen, true) === srcView.getUint32(pos + mlen, true)
            ) {
              mlen += 4;
            }
            while (mlen < maxLen && src[cand + mlen] === src[pos + mlen]) {
              mlen++;
            }
            const dist = pos - cand;
            if (mlen > bestLen || (mlen === bestLen && dist <= 256 && bestDist > 256)) {
              bestLen = mlen;
              bestDist = dist;
              if (bestLen >= maxLen || bestLen >= 256) break;
              tailByte = src[pos + bestLen];
            }
          }
          // `prev[pos & PREV_MASK]` just overwrote `(pos - MAX_DIST)`'s slot; cand === 0 also has no predecessor.
          if (cand <= minPos) break;
          const nextCand = prev[cand & PREV_MASK];
          if (nextCand >= cand) break;
          cand = nextCand;
        }
      }
    }

    // Require >= 4 bytes (or >= 5 when 2-byte distance so encoding saves bytes!)
    const minUseful = bestDist <= 256 ? 4 : 5;
    if (bestLen >= minUseful) {
      if (pos > litStart) {
        emitLiterals(litStart, pos - litStart);
      }

      if (op + 5 > outCap) grow(5);
      const d = bestDist - 1;
      if (bestDist <= 256) {
        if (bestLen <= 35) {
          out[op++] = 0x40 | (bestLen - 4);
          out[op++] = d;
        } else if (bestLen <= 291) {
          out[op++] = 0x60;
          out[op++] = bestLen - 0x24;
          out[op++] = d;
        } else {
          const m = bestLen - 0x124;
          out[op++] = 0x61;
          out[op++] = (m >>> 8) & 0xff;
          out[op++] = m & 0xff;
          out[op++] = d;
        }
      } else {
        if (bestLen <= 35) {
          out[op++] = 0x80 | (bestLen - 4);
          out[op++] = (d >>> 8) & 0xff;
          out[op++] = d & 0xff;
        } else if (bestLen <= 291) {
          out[op++] = 0xa0;
          out[op++] = bestLen - 0x24;
          out[op++] = (d >>> 8) & 0xff;
          out[op++] = d & 0xff;
        } else {
          const m = bestLen - 0x124;
          out[op++] = 0xa1;
          out[op++] = (m >>> 8) & 0xff;
          out[op++] = m & 0xff;
          out[op++] = (d >>> 8) & 0xff;
          out[op++] = d & 0xff;
        }
      }

      // Insert skipped positions into hash chains (capped for long RLE runs so O(n) stays fast!)
      const insertEnd = pos + bestLen < nMinus3 ? pos + bestLen : nMinus3;
      const insertLimit = pos + 64 < insertEnd ? pos + 64 : insertEnd;
      for (let p = pos + 1; p < insertLimit; p++) {
        const v4 = srcView.getUint32(p, true);
        const h = (Math.imul(v4, 0x9e3779b1) >>> (32 - HASH_BITS)) & HASH_MASK;
        prev[p & PREV_MASK] = head[h] - epoch;
        head[h] = p + epoch;
      }
      pos += bestLen;
      litStart = pos;
    } else {
      pos++;
    }
  }

  if (n > litStart) {
    emitLiterals(litStart, n - litStart);
  }
  if (appendTerminator) {
    if (op + 1 > outCap) grow(1);
    out[op++] = 0xc0;
  }
  return op === outCap ? out : out.slice(0, op);
}
