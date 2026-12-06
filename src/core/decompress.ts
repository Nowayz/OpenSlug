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
  let sp = srcOffset;
  const srcEnd = srcOffset + compressedSize;
  let dp = 0;

  while (sp < srcEnd) {
    const b = src[sp];
    const code = b >>> 5;
    const low = b & 0x1f;

    if (code === 0) {
      const len = low + 1;
      sp += 1;
      for (let k = 0; k < len; k++) {
        dst[dp++] = src[sp++];
      }
    } else if (code === 1) {
      let len: number;
      if (low === 0) {
        len = src[sp + 1] + 0x21;
        sp += 2;
      } else {
        len = ((src[sp + 1] << 8) | src[sp + 2]) + 0x121;
        sp += 3;
      }
      dst.set(src.subarray(sp, sp + len), dp);
      sp += len;
      dp += len;
    } else if (code <= 5) {
      let len: number;
      let dist: number;

      if (code === 2) {
        len = low + 4;
        dist = src[sp + 1] + 1;
        sp += 2;
      } else if (code === 3) {
        if (low === 0) {
          len = src[sp + 1] + 0x24;
          dist = src[sp + 2] + 1;
          sp += 3;
        } else {
          len = ((src[sp + 1] << 8) | src[sp + 2]) + 0x124;
          dist = src[sp + 3] + 1;
          sp += 4;
        }
      } else if (code === 4) {
        len = low + 4;
        dist = ((src[sp + 1] << 8) | src[sp + 2]) + 1;
        sp += 3;
      } else {
        // code === 5
        if (low === 0) {
          len = src[sp + 1] + 0x24;
          dist = ((src[sp + 2] << 8) | src[sp + 3]) + 1;
          sp += 4;
        } else {
          len = ((src[sp + 1] << 8) | src[sp + 2]) + 0x124;
          dist = ((src[sp + 3] << 8) | src[sp + 4]) + 1;
          sp += 5;
        }
      }

      // Note: must copy byte-by-byte because distance can be < length (overlapping RLE repeat)
      let ref = dp - dist;
      for (let k = 0; k < len; k++) {
        dst[dp++] = dst[ref++];
      }
    } else {
      break;
    }
  }

  if (dp !== expectedUncompressedSize) {
    throw new Error(
      `OpenSlug decompression size mismatch: decoded ${dp} bytes, expected ${expectedUncompressedSize}`
    );
  }
  return dst;
}
