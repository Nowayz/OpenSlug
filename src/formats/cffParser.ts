/**
 * Zero-Dependency OpenType CFF v1 (`CFF `) & Type 2 CharString Outline Parser.
 *
 * Extracts quadratic Bézier contours from PostScript CFF (`.otf`) fonts by interpreting
 * Type 2 CharStrings (including local/global subroutines, hintmask/cntrmask, flex operators,
 * and CID-keyed FDArray/FDSelect) and converting cubic Béziers to quadratics using Terathon's
 * exact `convertCubicToQuadratics(..., 1/1024)` algorithm (`slugfont.exe` `sub_140089480`).
 */

import type { Contour, QuadraticCurve } from '../core/types';
import { convertCubicToQuadratics } from '../core/math';

interface CffIndex {
  offsets: Uint32Array;
  dataStart: number;
  endOffset: number;
}

interface CffPrivateInfo {
  defaultWidthX: number;
  nominalWidthX: number;
  localSubrs: CffIndex | null;
}

export interface ParsedCffTable {
  glyphCount: number;
  getGlyphContours(glyphIndex: number, scale: number): Contour[];
}

function readIndex(bytes: Uint8Array, view: DataView, start: number): CffIndex {
  if (start + 2 > bytes.length) {
    return { offsets: new Uint32Array(0), dataStart: start, endOffset: start };
  }
  const count = view.getUint16(start, false);
  if (count === 0) {
    return { offsets: new Uint32Array(0), dataStart: start + 2, endOffset: start + 2 };
  }
  const offSize = bytes[start + 2];
  const offsets = new Uint32Array(count + 1);
  let p = start + 3;
  for (let i = 0; i <= count; i++) {
    let val = 0;
    for (let k = 0; k < offSize; k++) {
      val = (val << 8) | bytes[p++];
    }
    offsets[i] = val;
  }
  const dataStart = p - 1; // CFF offsets are 1-based!
  const endOffset = dataStart + offsets[count];
  return { offsets, dataStart, endOffset };
}

function getIndexSlice(bytes: Uint8Array, idx: CffIndex, i: number): Uint8Array | null {
  if (i < 0 || i + 1 >= idx.offsets.length) return null;
  const s = idx.dataStart + idx.offsets[i];
  const e = idx.dataStart + idx.offsets[i + 1];
  if (s < 0 || e > bytes.length || e < s) return null;
  return bytes.subarray(s, e);
}

function decodeCffReal(bytes: Uint8Array, posRef: { p: number }, end: number): number {
  let s = '';
  const nibs = ['0', '1', '2', '3', '4', '5', '6', '7', '8', '9', '.', 'E', 'E-', '', '-', ''];
  while (posRef.p < end) {
    const b = bytes[posRef.p++];
    const hi = b >>> 4;
    const lo = b & 0x0f;
    if (hi === 0x0f) break;
    s += nibs[hi];
    if (lo === 0x0f) break;
    s += nibs[lo];
  }
  const v = parseFloat(s);
  return Number.isFinite(v) ? v : 0;
}

function parseDict(bytes: Uint8Array, start: number, end: number): Map<number, number[]> {
  const dict = new Map<number, number[]>();
  const stack: number[] = [];
  const posRef = { p: start };

  while (posRef.p < end) {
    const b0 = bytes[posRef.p++];
    if (b0 <= 21) {
      let op = b0;
      if (b0 === 12 && posRef.p < end) {
        op = 1200 + bytes[posRef.p++];
      }
      dict.set(op, stack.slice());
      stack.length = 0;
    } else if (b0 === 28 && posRef.p + 2 <= end) {
      const v = (bytes[posRef.p] << 8) | bytes[posRef.p + 1];
      posRef.p += 2;
      stack.push(v >= 0x8000 ? v - 0x10000 : v);
    } else if (b0 === 29 && posRef.p + 4 <= end) {
      const v =
        (bytes[posRef.p] << 24) |
        (bytes[posRef.p + 1] << 16) |
        (bytes[posRef.p + 2] << 8) |
        bytes[posRef.p + 3];
      posRef.p += 4;
      stack.push(v);
    } else if (b0 === 30) {
      stack.push(decodeCffReal(bytes, posRef, end));
    } else if (b0 >= 32 && b0 <= 246) {
      stack.push(b0 - 139);
    } else if (b0 >= 247 && b0 <= 250 && posRef.p < end) {
      stack.push((b0 - 247) * 256 + bytes[posRef.p++] + 108);
    } else if (b0 >= 251 && b0 <= 254 && posRef.p < end) {
      stack.push(-(b0 - 251) * 256 - bytes[posRef.p++] - 108);
    }
  }
  return dict;
}

function parsePrivate(bytes: Uint8Array, view: DataView, cffStart: number, size: number, offset: number): CffPrivateInfo {
  const pStart = cffStart + offset;
  const pEnd = Math.min(bytes.length, pStart + size);
  const dict = parseDict(bytes, pStart, pEnd);
  const defaultWidthX = dict.get(20)?.[0] ?? 0;
  const nominalWidthX = dict.get(21)?.[0] ?? 0;
  const subrRel = dict.get(19)?.[0];
  const localSubrs =
    subrRel !== undefined && pStart + subrRel < bytes.length
      ? readIndex(bytes, view, pStart + subrRel)
      : null;
  return { defaultWidthX, nominalWidthX, localSubrs };
}

function subrBias(subrIndex: CffIndex | null): number {
  const count = subrIndex ? Math.max(0, subrIndex.offsets.length - 1) : 0;
  if (count < 1240) return 107;
  if (count < 33900) return 1131;
  return 32768;
}

/**
 * Parse an OpenType `CFF ` table at `[cffOffset, cffOffset + cffLength)`.
 */
export function parseCffTable(
  bytes: Uint8Array,
  view: DataView,
  cffOffset: number,
  _cffLength: number
): ParsedCffTable | null {
  if (cffOffset + 4 > bytes.length) return null;
  const major = bytes[cffOffset];
  const hdrSize = bytes[cffOffset + 2];
  if (major !== 1) return null;

  const nameIdx = readIndex(bytes, view, cffOffset + hdrSize);
  const topDictIdx = readIndex(bytes, view, nameIdx.endOffset);
  const stringIdx = readIndex(bytes, view, topDictIdx.endOffset);
  const globalSubrs = readIndex(bytes, view, stringIdx.endOffset);

  const topDictSlice = getIndexSlice(bytes, topDictIdx, 0);
  if (!topDictSlice) return null;
  const topDict = parseDict(
    bytes,
    topDictSlice.byteOffset - bytes.byteOffset,
    topDictSlice.byteOffset - bytes.byteOffset + topDictSlice.byteLength
  );

  const charStringsRel = topDict.get(17)?.[0];
  if (charStringsRel === undefined) return null;
  const charStringsIdx = readIndex(bytes, view, cffOffset + charStringsRel);
  const glyphCount = Math.max(0, charStringsIdx.offsets.length - 1);

  // Parse default Private DICT (non-CID fonts)
  const privEntry = topDict.get(18);
  const defaultPrivate: CffPrivateInfo =
    privEntry && privEntry.length >= 2
      ? parsePrivate(bytes, view, cffOffset, privEntry[0], privEntry[1])
      : { defaultWidthX: 0, nominalWidthX: 0, localSubrs: null };

  // Optional CID-keyed FDArray (`12 36`) & FDSelect (`12 37`)
  const fdPrivates: CffPrivateInfo[] = [];
  let fdSelectOffset = -1;
  const fdArrayRel = topDict.get(1236)?.[0];
  const fdSelectRel = topDict.get(1237)?.[0];
  if (fdArrayRel !== undefined && fdSelectRel !== undefined) {
    const fdIdx = readIndex(bytes, view, cffOffset + fdArrayRel);
    const fdCount = Math.max(0, fdIdx.offsets.length - 1);
    for (let i = 0; i < fdCount; i++) {
      const sl = getIndexSlice(bytes, fdIdx, i);
      if (!sl) {
        fdPrivates.push(defaultPrivate);
        continue;
      }
      const fdDict = parseDict(
        bytes,
        sl.byteOffset - bytes.byteOffset,
        sl.byteOffset - bytes.byteOffset + sl.byteLength
      );
      const pe = fdDict.get(18);
      fdPrivates.push(
        pe && pe.length >= 2
          ? parsePrivate(bytes, view, cffOffset, pe[0], pe[1])
          : defaultPrivate
      );
    }
    fdSelectOffset = cffOffset + fdSelectRel;
  }

  const getFdForGlyph = (gid: number): CffPrivateInfo => {
    if (fdSelectOffset < 0 || fdPrivates.length === 0) return defaultPrivate;
    const fmt = bytes[fdSelectOffset];
    if (fmt === 0) {
      const fd = bytes[fdSelectOffset + 1 + gid] ?? 0;
      return fdPrivates[fd] ?? defaultPrivate;
    }
    if (fmt === 3) {
      const nRanges = view.getUint16(fdSelectOffset + 1, false);
      let p = fdSelectOffset + 3;
      for (let i = 0; i < nRanges; i++) {
        const first = view.getUint16(p, false);
        const fd = bytes[p + 2];
        const nextFirst = view.getUint16(p + 3, false);
        if (gid >= first && gid < nextFirst) {
          return fdPrivates[fd] ?? defaultPrivate;
        }
        p += 3;
      }
    }
    return defaultPrivate;
  };

  const gBias = subrBias(globalSubrs);

  return {
    glyphCount,
    getGlyphContours(glyphIndex: number, scale: number): Contour[] {
      const cs = getIndexSlice(bytes, charStringsIdx, glyphIndex);
      if (!cs || cs.length === 0) return [];
      const priv = getFdForGlyph(glyphIndex);
      const lSubrs = priv.localSubrs;
      const lBias = subrBias(lSubrs);

      const contours: Contour[] = [];
      let curCurves: QuadraticCurve[] = [];
      let hasOpen = false;
      let startX = 0, startY = 0;
      let curX = 0, curY = 0;
      let nStems = 0;
      let haveWidth = false;

      const stack: number[] = [];
      const transient = new Float64Array(32);

      const closeContour = () => {
        if (!hasOpen) return;
        if (curCurves.length > 0) {
          const dx = startX - curX;
          const dy = startY - curY;
          if (dx * dx + dy * dy > 1e-10) {
            curCurves.push({
              x1: curX, y1: curY,
              x2: startX, y2: startY,
              x3: startX, y3: startY,
              isLine: true,
            });
          } else {
            curCurves[curCurves.length - 1].x3 = startX;
            curCurves[curCurves.length - 1].y3 = startY;
          }
          contours.push({ curves: curCurves });
        }
        curCurves = [];
        hasOpen = false;
      };

      const moveTo = (dx: number, dy: number) => {
        closeContour();
        curX += dx * scale;
        curY += dy * scale;
        startX = curX;
        startY = curY;
        hasOpen = true;
      };

      const lineTo = (dx: number, dy: number) => {
        const nx = curX + dx * scale;
        const ny = curY + dy * scale;
        if (Math.hypot(nx - curX, ny - curY) > 1e-7) {
          curCurves.push({ x1: curX, y1: curY, x2: nx, y2: ny, x3: nx, y3: ny, isLine: true });
        }
        curX = nx;
        curY = ny;
      };

      const curveTo = (dx1: number, dy1: number, dx2: number, dy2: number, dx3: number, dy3: number) => {
        const x1 = curX + dx1 * scale;
        const y1 = curY + dy1 * scale;
        const x2 = x1 + dx2 * scale;
        const y2 = y1 + dy2 * scale;
        const x3 = x2 + dx3 * scale;
        const y3 = y2 + dy3 * scale;
        const quads = convertCubicToQuadratics(curX, curY, x1, y1, x2, y2, x3, y3, 1 / 1024);
        for (const q of quads) curCurves.push(q);
        curX = x3;
        curY = y3;
      };

      const consumeWidthIfOdd = (expectedParity: number) => {
        if (!haveWidth) {
          if ((stack.length & 1) === expectedParity) {
            stack.shift();
          }
          haveWidth = true;
        }
      };

      const exec = (code: Uint8Array, depth: number): boolean => {
        if (depth > 16) return false;
        let p = 0;
        const len = code.length;
        while (p < len) {
          const b0 = code[p++];
          if (b0 >= 32 && b0 <= 246) {
            stack.push(b0 - 139);
          } else if (b0 >= 247 && b0 <= 250 && p < len) {
            stack.push((b0 - 247) * 256 + code[p++] + 108);
          } else if (b0 >= 251 && b0 <= 254 && p < len) {
            stack.push(-(b0 - 251) * 256 - code[p++] - 108);
          } else if (b0 === 28 && p + 2 <= len) {
            const v = (code[p] << 8) | code[p + 1];
            p += 2;
            stack.push(v >= 0x8000 ? v - 0x10000 : v);
          } else if (b0 === 255 && p + 4 <= len) {
            const v = (code[p] << 24) | (code[p + 1] << 16) | (code[p + 2] << 8) | code[p + 3];
            p += 4;
            stack.push(v / 65536);
          } else if (b0 === 1 || b0 === 3 || b0 === 18 || b0 === 23) {
            // hstem / vstem / hstemhm / vstemhm
            consumeWidthIfOdd(1);
            nStems += stack.length >>> 1;
            stack.length = 0;
          } else if (b0 === 19 || b0 === 20) {
            // hintmask / cntrmask
            consumeWidthIfOdd(1);
            nStems += stack.length >>> 1;
            stack.length = 0;
            p += (nStems + 7) >>> 3;
          } else if (b0 === 4) {
            // vmoveto
            consumeWidthIfOdd(0); // 2 args -> width + dy
            if (stack.length >= 1) moveTo(0, stack[0]);
            stack.length = 0;
          } else if (b0 === 22) {
            // hmoveto
            consumeWidthIfOdd(0);
            if (stack.length >= 1) moveTo(stack[0], 0);
            stack.length = 0;
          } else if (b0 === 21) {
            // rmoveto
            consumeWidthIfOdd(1); // 3 args -> width + dx + dy
            if (stack.length >= 2) moveTo(stack[0], stack[1]);
            stack.length = 0;
          } else if (b0 === 5) {
            // rlineto
            for (let i = 0; i + 1 < stack.length; i += 2) lineTo(stack[i], stack[i + 1]);
            stack.length = 0;
          } else if (b0 === 6) {
            // hlineto
            let horiz = true;
            for (let i = 0; i < stack.length; i++) {
              if (horiz) lineTo(stack[i], 0);
              else lineTo(0, stack[i]);
              horiz = !horiz;
            }
            stack.length = 0;
          } else if (b0 === 7) {
            // vlineto
            let horiz = false;
            for (let i = 0; i < stack.length; i++) {
              if (horiz) lineTo(stack[i], 0);
              else lineTo(0, stack[i]);
              horiz = !horiz;
            }
            stack.length = 0;
          } else if (b0 === 8) {
            // rrcurveto
            for (let i = 0; i + 5 < stack.length; i += 6) {
              curveTo(stack[i], stack[i + 1], stack[i + 2], stack[i + 3], stack[i + 4], stack[i + 5]);
            }
            stack.length = 0;
          } else if (b0 === 24) {
            // rcurveline
            let i = 0;
            while (i + 7 < stack.length) {
              curveTo(stack[i], stack[i + 1], stack[i + 2], stack[i + 3], stack[i + 4], stack[i + 5]);
              i += 6;
            }
            if (i + 1 < stack.length) lineTo(stack[i], stack[i + 1]);
            stack.length = 0;
          } else if (b0 === 25) {
            // rlinecurve
            let i = 0;
            while (i + 7 < stack.length) {
              lineTo(stack[i], stack[i + 1]);
              i += 2;
            }
            if (i + 5 < stack.length) {
              curveTo(stack[i], stack[i + 1], stack[i + 2], stack[i + 3], stack[i + 4], stack[i + 5]);
            }
            stack.length = 0;
          } else if (b0 === 26) {
            // vvcurveto
            let i = 0;
            let dx1 = 0;
            if ((stack.length & 1) !== 0) dx1 = stack[i++];
            while (i + 3 < stack.length) {
              curveTo(dx1, stack[i], stack[i + 1], stack[i + 2], 0, stack[i + 3]);
              dx1 = 0;
              i += 4;
            }
            stack.length = 0;
          } else if (b0 === 27) {
            // hhcurveto
            let i = 0;
            let dy1 = 0;
            if ((stack.length & 1) !== 0) dy1 = stack[i++];
            while (i + 3 < stack.length) {
              curveTo(stack[i], dy1, stack[i + 1], stack[i + 2], stack[i + 3], 0);
              dy1 = 0;
              i += 4;
            }
            stack.length = 0;
          } else if (b0 === 30) {
            // vhcurveto
            let i = 0;
            let vertical = true;
            while (i + 3 < stack.length) {
              const isLastOdd = i + 5 === stack.length;
              if (vertical) {
                const dx3 = isLastOdd ? stack[i + 4] : 0;
                curveTo(0, stack[i], stack[i + 1], stack[i + 2], stack[i + 3], dx3);
              } else {
                const dy3 = isLastOdd ? stack[i + 4] : 0;
                curveTo(stack[i], 0, stack[i + 1], stack[i + 2], dy3, stack[i + 3]);
              }
              i += isLastOdd ? 5 : 4;
              vertical = !vertical;
            }
            stack.length = 0;
          } else if (b0 === 31) {
            // hvcurveto
            let i = 0;
            let horiz = true;
            while (i + 3 < stack.length) {
              const isLastOdd = i + 5 === stack.length;
              if (horiz) {
                const dy3 = isLastOdd ? stack[i + 4] : 0;
                curveTo(stack[i], 0, stack[i + 1], stack[i + 2], dy3, stack[i + 3]);
              } else {
                const dx3 = isLastOdd ? stack[i + 4] : 0;
                curveTo(0, stack[i], stack[i + 1], stack[i + 2], stack[i + 3], dx3);
              }
              i += isLastOdd ? 5 : 4;
              horiz = !horiz;
            }
            stack.length = 0;
          } else if (b0 === 10) {
            // callsubr
            const idx = (stack.pop() ?? 0) + lBias;
            const sub = lSubrs ? getIndexSlice(bytes, lSubrs, idx) : null;
            if (sub && exec(sub, depth + 1)) return true;
          } else if (b0 === 29) {
            // callgsubr
            const idx = (stack.pop() ?? 0) + gBias;
            const sub = getIndexSlice(bytes, globalSubrs, idx);
            if (sub && exec(sub, depth + 1)) return true;
          } else if (b0 === 11) {
            // return
            return false;
          } else if (b0 === 14) {
            // endchar
            closeContour();
            stack.length = 0;
            return true;
          } else if (b0 === 12 && p < len) {
            const esc = code[p++];
            switch (esc) {
              case 3: { const b = stack.pop() ?? 0, a = stack.pop() ?? 0; stack.push(a && b ? 1 : 0); break; }
              case 4: { const b = stack.pop() ?? 0, a = stack.pop() ?? 0; stack.push(a || b ? 1 : 0); break; }
              case 5: { const a = stack.pop() ?? 0; stack.push(a ? 0 : 1); break; }
              case 9: { const a = stack.pop() ?? 0; stack.push(Math.abs(a)); break; }
              case 10: { const b = stack.pop() ?? 0, a = stack.pop() ?? 0; stack.push(a + b); break; }
              case 11: { const b = stack.pop() ?? 0, a = stack.pop() ?? 0; stack.push(a - b); break; }
              case 12: { const b = stack.pop() ?? 1, a = stack.pop() ?? 0; stack.push(b ? a / b : 0); break; }
              case 14: { const a = stack.pop() ?? 0; stack.push(-a); break; }
              case 15: { const b = stack.pop() ?? 0, a = stack.pop() ?? 0; stack.push(a === b ? 1 : 0); break; }
              case 18: { stack.pop(); break; }
              case 20: { const i = stack.pop() ?? 0, v = stack.pop() ?? 0; if (i >= 0 && i < 32) transient[i | 0] = v; break; }
              case 21: { const i = stack.pop() ?? 0; stack.push(i >= 0 && i < 32 ? transient[i | 0] : 0); break; }
              case 22: {
                const v2 = stack.pop() ?? 0, v1 = stack.pop() ?? 0, s2 = stack.pop() ?? 0, s1 = stack.pop() ?? 0;
                stack.push(v1 <= v2 ? s1 : s2);
                break;
              }
              case 23: { stack.push(Math.random()); break; }
              case 24: { const b = stack.pop() ?? 0, a = stack.pop() ?? 0; stack.push(a * b); break; }
              case 26: { const a = stack.pop() ?? 0; stack.push(Math.sqrt(Math.max(0, a))); break; }
              case 27: { if (stack.length > 0) stack.push(stack[stack.length - 1]); break; }
              case 28: { const b = stack.pop() ?? 0, a = stack.pop() ?? 0; stack.push(b, a); break; }
              case 29: {
                const i = Math.max(0, Math.min(stack.length - 2, (stack.pop() ?? 0) | 0));
                stack.push(stack[stack.length - 1 - i]);
                break;
              }
              case 34: {
                // hflex
                if (stack.length >= 7) {
                  curveTo(stack[0], 0, stack[1], stack[2], stack[3], 0);
                  curveTo(stack[4], 0, stack[5], -stack[2], stack[6], 0);
                }
                stack.length = 0;
                break;
              }
              case 35: {
                // flex
                if (stack.length >= 12) {
                  curveTo(stack[0], stack[1], stack[2], stack[3], stack[4], stack[5]);
                  curveTo(stack[6], stack[7], stack[8], stack[9], stack[10], stack[11]);
                }
                stack.length = 0;
                break;
              }
              case 36: {
                // hflex1
                if (stack.length >= 9) {
                  const dyEnd = -(stack[1] + stack[3] + stack[7]);
                  curveTo(stack[0], stack[1], stack[2], stack[3], stack[4], 0);
                  curveTo(stack[5], 0, stack[6], stack[7], stack[8], dyEnd);
                }
                stack.length = 0;
                break;
              }
              case 37: {
                // flex1
                if (stack.length >= 11) {
                  const dxSum = stack[0] + stack[2] + stack[4] + stack[6] + stack[8];
                  const dySum = stack[1] + stack[3] + stack[5] + stack[7] + stack[9];
                  const isHoriz = Math.abs(dxSum) > Math.abs(dySum);
                  curveTo(stack[0], stack[1], stack[2], stack[3], stack[4], stack[5]);
                  curveTo(
                    stack[6], stack[7], stack[8], stack[9],
                    isHoriz ? stack[10] : -dxSum,
                    isHoriz ? -dySum : stack[10]
                  );
                }
                stack.length = 0;
                break;
              }
              default:
                stack.length = 0;
                break;
            }
          }
        }
        return false;
      };

      exec(cs, 0);
      closeContour();
      return contours;
    },
  };
}
