/**
 * Exact byte-oriented LZ77 decompressor used by `.slug` v7.6 binary files (`COMP` chunks).
 *
 * Packet control byte (`b = src[i]`):
 * - `code = b >> 5`, `low = b & 0x1F`
 * - `code == 0`: short literal run, len = low + 1 (1..32)
 * - `code == 1`: long literal run
 *     - low == 0: len = src[i+1] + 0x21 (33..288)
 *     - low != 0: len = ((src[i+1] << 8) | src[i+2]) + 0x121 (289..65824)
 * - `code == 2`: short match, 1-byte distance (len = low + 4, dist = src[i+1] + 1)
 * - `code == 3`: long match, 1-byte distance
 *     - low == 0: len = src[i+1] + 0x24, dist = src[i+2] + 1
 *     - low != 0: len = ((src[i+1] << 8) | src[i+2]) + 0x124, dist = src[i+3] + 1
 * - `code == 4`: short match, 2-byte distance (len = low + 4, dist = ((src[i+1] << 8) | src[i+2]) + 1)
 * - `code == 5`: long match, 2-byte distance
 *     - low == 0: len = src[i+1] + 0x24, dist = ((src[i+2] << 8) | src[i+3]) + 1
 *     - low != 0: len = ((src[i+1] << 8) | src[i+2]) + 0x124, dist = ((src[i+3] << 8) | src[i+4]) + 1
 * - `code >= 6`: end of stream
 */
export function decompressSlugBlock(
  src: Uint8Array,
  srcOffset: number,
  compressedSize: number,
  expectedUncompressedSize: number
): Uint8Array {
  const dst = new Uint8Array(expectedUncompressedSize);
  const dstView = new DataView(dst.buffer);
  const srcView = new DataView(src.buffer, src.byteOffset, src.byteLength);
  let sp = srcOffset;
  const srcEnd = srcOffset + compressedSize;
  let dp = 0;
  // Wild-copy guards: 8-byte / 4-byte writes may overshoot `end` by up to 7 / 3 bytes,
  // so fast paths only trigger while `end <= expected - 8` (or `- 4`) and `ref >= 0`.
  const safeEnd4 = expectedUncompressedSize - 4;
  const safeEnd8 = expectedUncompressedSize - 8;
  const srcSafe8 = src.length - 8;

  // Dispatch ordered by measured `.slug` packet frequencies:
  // code 2 (~49%), code 4 (~24%), code 0 (~20%), codes 1/3/5 (~1-2% combined).
  while (sp < srcEnd) {
    const b = src[sp++];
    const code = b >>> 5;

    let len: number;
    let dist: number;

    if (code === 2) {
      // Short match (len 4..35), 1-byte distance (1..256)
      len = (b & 0x1f) + 4;
      dist = src[sp++] + 1;
    } else if (code === 4) {
      // Short match (len 4..35), 2-byte distance (1..65536)
      len = (b & 0x1f) + 4;
      dist = ((src[sp] << 8) | src[sp + 1]) + 1;
      sp += 2;
    } else if (code === 0) {
      // Short literal run (1..32): 64-bit wild copy (unboxed by V8 TurboFan)
      len = b + 1;
      const end = dp + len;
      if (end <= safeEnd8 && sp + len <= srcSafe8) {
        let p = dp;
        let s = sp;
        dstView.setBigUint64(p, srcView.getBigUint64(s, true), true);
        if (len > 8) {
          p += 8;
          s += 8;
          while (p < end) {
            dstView.setBigUint64(p, srcView.getBigUint64(s, true), true);
            p += 8;
            s += 8;
          }
        }
        dp = end;
        sp += len;
      } else {
        while (dp < end) dst[dp++] = src[sp++];
      }
      continue;
    } else if (code === 1) {
      // Long literal run (33..65824)
      if (b === 0x20) {
        len = src[sp++] + 0x21;
      } else {
        len = ((src[sp] << 8) | src[sp + 1]) + 0x121;
        sp += 2;
      }
      dst.set(src.subarray(sp, sp + len), dp);
      sp += len;
      dp += len;
      continue;
    } else if (code === 3) {
      // Long match, 1-byte distance
      if (b === 0x60) {
        len = src[sp++] + 0x24;
      } else {
        len = ((src[sp] << 8) | src[sp + 1]) + 0x124;
        sp += 2;
      }
      dist = src[sp++] + 1;
    } else if (code === 5) {
      // Long match, 2-byte distance
      if (b === 0xa0) {
        len = src[sp++] + 0x24;
      } else {
        len = ((src[sp] << 8) | src[sp + 1]) + 0x124;
        sp += 2;
      }
      dist = ((src[sp] << 8) | src[sp + 1]) + 1;
      sp += 2;
    } else {
      // code >= 6: end of stream
      break;
    }

    // Match copy (`len >= 4` guaranteed for all match opcodes).
    // Preserves exact overlapping RLE semantics when `dist < len`.
    let ref = dp - dist;
    const end = dp + len;
    if (len >= 128 && ref >= 0 && end <= expectedUncompressedSize) {
      if (dist >= len) {
        dst.copyWithin(dp, ref, ref + len);
        dp = end;
      } else if (dist === 1) {
        dst.fill(dst[ref], dp, end);
        dp = end;
      } else {
        // Seed initial non-overlapping period `dist`, then double via native copyWithin
        dst.copyWithin(dp, ref, ref + dist);
        let copied = dist;
        while (copied < len) {
          const rem = len - copied;
          const chunk = copied < rem ? copied : rem;
          dst.copyWithin(dp + copied, dp, dp + chunk);
          copied += chunk;
        }
        dp = end;
      }
    } else if (dist >= 8 && ref >= 0 && end <= safeEnd8) {
      // Safe when `8 <= dist < len` because each 8B load precedes its 8B store at `p >= ref + 8`.
      let p = dp;
      dstView.setBigUint64(p, dstView.getBigUint64(ref, true), true);
      if (len > 8) {
        p += 8;
        ref += 8;
        while (p < end) {
          dstView.setBigUint64(p, dstView.getBigUint64(ref, true), true);
          p += 8;
          ref += 8;
        }
      }
      dp = end;
    } else if (dist >= 4 && ref >= 0 && end <= safeEnd4) {
      // Safe when `4 <= dist < len` because each 4B load precedes its 4B store at `p >= ref + 4`.
      let p = dp;
      dstView.setUint32(p, dstView.getUint32(ref, true), true);
      if (len > 4) {
        p += 4;
        ref += 4;
        while (p < end) {
          dstView.setUint32(p, dstView.getUint32(ref, true), true);
          p += 4;
          ref += 4;
        }
      }
      dp = end;
    } else if (dist === 1 && ref >= 0 && end <= safeEnd4) {
      const byte = dst[ref];
      const word = (byte | (byte << 8) | (byte << 16) | (byte << 24)) >>> 0;
      let p = dp;
      while (p < end) {
        dstView.setUint32(p, word, true);
        p += 4;
      }
      dp = end;
    } else if (dist === 2 && ref >= 0 && end <= safeEnd4) {
      const half = dst[ref] | (dst[ref + 1] << 8);
      const word = (half | (half << 16)) >>> 0;
      let p = dp;
      while (p < end) {
        dstView.setUint32(p, word, true);
        p += 4;
      }
      dp = end;
    } else {
      while (dp < end) {
        dst[dp++] = dst[ref++];
      }
    }
  }

  if (dp !== expectedUncompressedSize) {
    throw new Error(
      `OpenSlug decompression size mismatch: decoded ${dp} bytes, expected ${expectedUncompressedSize}`
    );
  }
  return dst;
}
