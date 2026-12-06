/**
 * Lightweight Bidirectional (BiDi) visual run reordering and Arabic contextual cursive joining.
 *
 * Handles Arabic, Hebrew, and mixed LTR/RTL runs (such as SlugDemo's bidirectional sample:
 * "تقديم الخط على GPU مباشرة من نقاط التحكم Bézier") cleanly without external ICU bundles.
 */

// [isolated, final, initial, medial] Unicode Presentation Forms-B table for Arabic letters
const ARABIC_FORMS: Record<number, [number, number, number, number]> = {
  0x0621: [0xfe80, 0xfe80, 0xfe80, 0xfe80], // HAMZA
  0x0622: [0xfe81, 0xfe82, 0xfe81, 0xfe82], // ALEF WITH MADDA
  0x0623: [0xfe83, 0xfe84, 0xfe83, 0xfe84], // ALEF WITH HAMZA ABOVE
  0x0624: [0xfe85, 0xfe86, 0xfe85, 0xfe86], // WAW WITH HAMZA
  0x0625: [0xfe87, 0xfe88, 0xfe87, 0xfe88], // ALEF WITH HAMZA BELOW
  0x0626: [0xfe89, 0xfe8a, 0xfe8b, 0xfe8c], // YEH WITH HAMZA
  0x0627: [0xfe8d, 0xfe8e, 0xfe8d, 0xfe8e], // ALEF
  0x0628: [0xfe8f, 0xfe90, 0xfe91, 0xfe92], // BEH
  0x0629: [0xfe93, 0xfe94, 0xfe93, 0xfe94], // TEH MARBUTA
  0x062a: [0xfe95, 0xfe96, 0xfe97, 0xfe98], // TEH
  0x062b: [0xfe99, 0xfe9a, 0xfe9b, 0xfe9c], // THEH
  0x062c: [0xfe9d, 0xfe9e, 0xfe9f, 0xfea0], // JEEM
  0x062d: [0xfea1, 0xfea2, 0xfea3, 0xfea4], // HAH
  0x062e: [0xfea5, 0xfea6, 0xfea7, 0xfea8], // KHAH
  0x062f: [0xfea9, 0xfeaa, 0xfea9, 0xfeaa], // DAL
  0x0630: [0xfeab, 0xfeac, 0xfeab, 0xfeac], // THAL
  0x0631: [0xfead, 0xfeae, 0xfead, 0xfeae], // REH
  0x0632: [0xfeaf, 0xfeb0, 0xfeaf, 0xfeb0], // ZAIN
  0x0633: [0xfeb1, 0xfeb2, 0xfeb3, 0xfeb4], // SEEN
  0x0634: [0xfeb5, 0xfeb6, 0xfeb7, 0xfeb8], // SHEEN
  0x0635: [0xfeb9, 0xfeba, 0xfebb, 0xfebc], // SAD
  0x0636: [0xfebd, 0xfebe, 0xfebf, 0xfec0], // DAD
  0x0637: [0xfec1, 0xfec2, 0xfec3, 0xfec4], // TAH
  0x0638: [0xfec5, 0xfec6, 0xfec7, 0xfec8], // ZAH
  0x0639: [0xfec9, 0xfeca, 0xfecb, 0xfecc], // AIN
  0x063a: [0xfecd, 0xfece, 0xfecf, 0xfed0], // GHAIN
  0x0641: [0xfed1, 0xfed2, 0xfed3, 0xfed4], // FEH
  0x0642: [0xfed5, 0xfed6, 0xfed7, 0xfed8], // QAF
  0x0643: [0xfed9, 0xfeda, 0xfedb, 0xfedc], // KAF
  0x0644: [0xfedd, 0xfede, 0xfedf, 0xfee0], // LAM
  0x0645: [0xfee1, 0xfee2, 0xfee3, 0xfee4], // MEEM
  0x0646: [0xfee5, 0xfee6, 0xfee7, 0xfee8], // NOON
  0x0647: [0xfee9, 0xfeea, 0xfeeb, 0xfeec], // HEH
  0x0648: [0xfeed, 0xfeee, 0xfeed, 0xfeee], // WAW
  0x0649: [0xfeef, 0xfef0, 0xfeef, 0xfef0], // ALEF MAKSURA
  0x064a: [0xfef1, 0xfef2, 0xfef3, 0xfef4], // YEH
};

// Letters that join ONLY to the preceding (right-hand) letter, NOT to the following letter
const RIGHT_JOIN_ONLY = new Set<number>([
  0x0622, 0x0623, 0x0624, 0x0625, 0x0627, 0x0629, 0x062f, 0x0630, 0x0631, 0x0632, 0x0648, 0x0649,
]);

// Lam + Alef mandatory ligatures: [isolated, final]
const LAM_ALEF: Record<number, [number, number]> = {
  0x0622: [0xfef5, 0xfef6],
  0x0623: [0xfef7, 0xfef8],
  0x0625: [0xfef9, 0xfefa],
  0x0627: [0xfefb, 0xfefc],
};

export function isRTLCodePoint(cp: number): boolean {
  return (
    (cp >= 0x0590 && cp <= 0x08ff) || // Hebrew, Arabic, Syriac, Thaana
    (cp >= 0xfb1d && cp <= 0xfdff) || // Hebrew/Arabic Presentation Forms-A
    (cp >= 0xfe70 && cp <= 0xfeff)    // Arabic Presentation Forms-B
  );
}

export function isStrongLTRCodePoint(cp: number): boolean {
  return (
    (cp >= 0x0041 && cp <= 0x005a) || // A-Z
    (cp >= 0x0061 && cp <= 0x007a) || // a-z
    (cp >= 0x00c0 && cp <= 0x024f) || // Latin Extended
    (cp >= 0x0370 && cp <= 0x052f) || // Greek, Cyrillic
    (cp >= 0x4e00 && cp <= 0x9fff)    // CJK
  );
}

export function isTransparentMark(cp: number): boolean {
  return (
    (cp >= 0x0300 && cp <= 0x036f) || // Combining Diacritical Marks
    (cp >= 0x064b && cp <= 0x065f) || // Arabic Harakat
    (cp >= 0x0591 && cp <= 0x05c7)    // Hebrew points
  );
}

/**
 * BiDi paired bracket mirroring table (UAX #9 / SlugVulkan.exe `0x14004CB60`).
 */
const BIDI_MIRROR_PAIRS: Record<number, number> = {
  0x0028: 0x0029, 0x0029: 0x0028, // ( )
  0x003c: 0x003e, 0x003e: 0x003c, // < >
  0x005b: 0x005d, 0x005d: 0x005b, // [ ]
  0x007b: 0x007d, 0x007d: 0x007b, // { }
  0x00ab: 0x00bb, 0x00bb: 0x00ab, // « »
  0x2039: 0x203a, 0x203a: 0x2039, // ‹ ›
  0x27e8: 0x27e9, 0x27e9: 0x27e8, // ⟨ ⟩
  0x27ea: 0x27eb, 0x27eb: 0x27ea, // ⟪ ⟫
  0x3008: 0x3009, 0x3009: 0x3008, // 〈 〉
  0x300a: 0x300b, 0x300b: 0x300a, // 《 》
};

export function mirrorBidiBracket(cp: number): number {
  return BIDI_MIRROR_PAIRS[cp] ?? cp;
}

/**
 * Compute per-character Arabic contextual joining form masks matching `.slug` alternate tags:
 * - `0`          : non-Arabic or isolated (no substitution needed unless `0x04000000`)
 * - `0x01000000` : `init` (initial)
 * - `0x02000000` : `medi` (medial)
 * - `0x03000000` : `fina` (final)
 * - `0x04000000` : `isol` (isolated)
 *
 * Honors ZWNJ (`U+200C`), ZWJ (`U+200D`), and skips transparent combining marks (`0x064B..0x065F`).
 */
export function computeArabicJoiningForms(cps: number[]): Uint32Array {
  const n = cps.length;
  const forms = new Uint32Array(n);

  const isArabicJoinable = (cp: number): boolean =>
    cp === 0x0640 || (cp >= 0x0620 && cp <= 0x064a && cp !== 0x0621) || (cp >= 0x0671 && cp <= 0x06d3);
  const canJoinLeft = (cp: number): boolean =>
    cp === 0x200d || cp === 0x0640 || (isArabicJoinable(cp) && !RIGHT_JOIN_ONLY.has(cp));
  const canJoinRight = (cp: number): boolean =>
    cp === 0x200d || cp === 0x0640 || isArabicJoinable(cp);

  for (let i = 0; i < n; i++) {
    const cp = cps[i];
    if (!isArabicJoinable(cp) || cp === 0x0640) continue;

    let prev = 0;
    for (let j = i - 1; j >= 0; j--) {
      if (isTransparentMark(cps[j])) continue;
      prev = cps[j];
      break;
    }
    let next = 0;
    for (let j = i + 1; j < n; j++) {
      if (isTransparentMark(cps[j])) continue;
      next = cps[j];
      break;
    }

    const joinPrev = prev !== 0 && prev !== 0x200c && canJoinLeft(prev) && canJoinRight(cp);
    const joinNext = next !== 0 && next !== 0x200c && canJoinLeft(cp) && canJoinRight(next);

    if (joinPrev && joinNext) forms[i] = 0x02000000;      // medi
    else if (joinPrev) forms[i] = 0x03000000;             // fina
    else if (joinNext) forms[i] = 0x01000000;             // init
    else forms[i] = 0x04000000;                           // isol
  }
  return forms;
}

/** Map a single Arabic base codepoint + joining form tag (`0x01000000..0x04000000`) to Unicode Presentation Forms-B fallback. */
export function arabicPresentationFormFallback(cp: number, formTag: number): number | null {
  const entry = ARABIC_FORMS[cp];
  if (!entry) return null;
  if (formTag === 0x01000000) return entry[2]; // init
  if (formTag === 0x02000000) return entry[3]; // medi
  if (formTag === 0x03000000) return entry[1]; // fina
  return entry[0];                             // isol
}

/**
 * Shape Arabic code points into their contextual Presentation Forms-B (isolated/initial/medial/final
 * plus Lam-Alef ligatures), honoring ZWNJ (U+200C) and ZWJ (U+200D).
 */
export function shapeArabicCodePoints(cps: number[], enabled: boolean): number[] {
  if (!enabled) return cps;
  let hasArabic = false;
  for (const cp of cps) {
    if (cp >= 0x0621 && cp <= 0x064a) {
      hasArabic = true;
      break;
    }
  }
  if (!hasArabic) return cps;

  const canConnectAfter = (cp: number) =>
    cp === 0x200d || (ARABIC_FORMS[cp] !== undefined && cp !== 0x0621 && !RIGHT_JOIN_ONLY.has(cp));
  const canConnectBefore = (cp: number) =>
    cp === 0x200d || (ARABIC_FORMS[cp] !== undefined && cp !== 0x0621);

  const out: number[] = [];
  for (let i = 0; i < cps.length; i++) {
    const cp = cps[i];
    if (cp === 0x200c) continue; // Strip ZWNJ after preventing joining

    const forms = ARABIC_FORMS[cp];
    if (!forms) {
      out.push(cp);
      continue;
    }

    // Find previous non-transparent character
    let prev = 0;
    for (let j = i - 1; j >= 0; j--) {
      if (!isTransparentMark(cps[j])) {
        prev = cps[j];
        break;
      }
    }
    // Find next non-transparent character
    let nextIdx = -1;
    let next = 0;
    for (let j = i + 1; j < cps.length; j++) {
      if (!isTransparentMark(cps[j])) {
        next = cps[j];
        nextIdx = j;
        break;
      }
    }

    const joinPrev = canConnectAfter(prev);

    // Mandatory Lam-Alef ligature
    if (cp === 0x0644 && nextIdx >= 0 && LAM_ALEF[next]) {
      out.push(joinPrev ? LAM_ALEF[next][1] : LAM_ALEF[next][0]);
      i = nextIdx;
      continue;
    }

    const joinNext = !RIGHT_JOIN_ONLY.has(cp) && cp !== 0x0621 && canConnectBefore(next);
    if (joinPrev && joinNext) out.push(forms[3]);       // medial
    else if (joinPrev) out.push(forms[1]);              // final
    else if (joinNext) out.push(forms[2]);              // initial
    else out.push(forms[0]);                            // isolated
  }
  return out;
}

export interface BidiItem<T> {
  item: T;
  codePoint: number;
}

/**
 * Reorder items on a single visual line according to base paragraph direction ('ltr' or 'rtl')
 * and embedded opposite-direction runs (UAX #9 simplified L2 reordering).
 */
export function reorderBidiLine<T>(
  items: BidiItem<T>[],
  baseDirection: 'ltr' | 'rtl'
): BidiItem<T>[] {
  if (items.length <= 1) return items;

  // Detect whether any RTL character exists on this line
  let hasRTL = baseDirection === 'rtl';
  if (!hasRTL) {
    for (const it of items) {
      if (isRTLCodePoint(it.codePoint)) {
        hasRTL = true;
        break;
      }
    }
  }
  if (!hasRTL) return items;

  // Determine strong paragraph direction if first strong char is RTL
  let paraRTL = baseDirection === 'rtl';
  if (!paraRTL) {
    for (const it of items) {
      if (isRTLCodePoint(it.codePoint)) {
        paraRTL = true;
        break;
      }
      if (isStrongLTRCodePoint(it.codePoint)) {
        paraRTL = false;
        break;
      }
    }
  }

  // Assign embedding levels: 0 = LTR, 1 = RTL, 2 = LTR inside RTL
  const n = items.length;
  const levels = new Uint8Array(n);
  const baseLevel = paraRTL ? 1 : 0;

  // Classify strong types: 1 = L, 2 = R, 0 = neutral
  const types = new Uint8Array(n);
  for (let i = 0; i < n; i++) {
    const cp = items[i].codePoint;
    if (cp === 0x200e) types[i] = 1; // LRM
    else if (cp === 0x200f) types[i] = 2; // RLM
    else if (isRTLCodePoint(cp)) types[i] = 2;
    else if (isStrongLTRCodePoint(cp) || (cp >= 0x30 && cp <= 0x39)) types[i] = 1;
    else types[i] = 0;
  }

  // Resolve neutrals between same strong types, otherwise paragraph direction
  for (let i = 0; i < n; i++) {
    if (types[i] === 0) {
      let prevT = 0;
      for (let j = i - 1; j >= 0; j--) {
        if (types[j] !== 0) {
          prevT = types[j];
          break;
        }
      }
      let nextT = 0;
      for (let j = i + 1; j < n; j++) {
        if (types[j] !== 0) {
          nextT = types[j];
          break;
        }
      }
      if (prevT !== 0 && prevT === nextT) {
        types[i] = prevT;
      } else {
        types[i] = paraRTL ? 2 : 1;
      }
    }
    if (paraRTL) {
      levels[i] = types[i] === 1 ? 2 : 1;
    } else {
      levels[i] = types[i] === 2 ? 1 : 0;
    }
  }

  // Keep combining marks attached to their preceding base's level
  for (let i = 1; i < n; i++) {
    if (isTransparentMark(items[i].codePoint)) {
      levels[i] = levels[i - 1];
    }
  }

  // UAX #9 L2: Reverse contiguous sequences from maxLevel down to 1
  const out = items.slice();
  const lv = levels.slice();
  for (let lvl = 2; lvl >= 1; lvl--) {
    let i = 0;
    while (i < n) {
      if (lv[i] >= lvl) {
        let j = i + 1;
        while (j < n && lv[j] >= lvl) j++;
        // Reverse [i, j) while keeping base+combining mark clusters together
        const slice = out.slice(i, j);
        const clusters: BidiItem<T>[][] = [];
        for (const el of slice) {
          if (clusters.length > 0 && isTransparentMark(el.codePoint)) {
            clusters[clusters.length - 1].push(el);
          } else {
            clusters.push([el]);
          }
        }
        clusters.reverse();
        let k = i;
        for (const cl of clusters) {
          for (const el of cl) out[k++] = el;
        }
        // Mirror levels accordingly
        let a = i, b = j - 1;
        while (a < b) {
          const tmp = lv[a]; lv[a] = lv[b]; lv[b] = tmp;
          a++; b--;
        }
        i = j;
      } else {
        i++;
      }
    }
  }

  void baseLevel;
  return out;
}
