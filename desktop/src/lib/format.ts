// SPDX-License-Identifier: Apache-2.0
/**
 * Lossless decimal-string byte formatting and safe numeric presentation helpers.
 * Uses `BigInt` for byte counts so values above `Number.MAX_SAFE_INTEGER` stay exact.
 */

const KIB = 1024n;
const MIB = KIB * 1024n;
const GIB = MIB * 1024n;
const TIB = GIB * 1024n;

function parseByteString(raw: string | number | null | undefined): bigint | null {
  if (raw === null || raw === undefined) {
    return null;
  }
  const text = typeof raw === "number" ? (Number.isSafeInteger(raw) && raw >= 0 ? String(raw) : "") : raw.trim();
  if (!/^\d+$/.test(text)) {
    return null;
  }
  try {
    return BigInt(text);
  } catch {
    return null;
  }
}

export function formatBytesStr(
  raw: string | number | null | undefined,
  zeroMeansUnknown = false
): string {
  const bytes = parseByteString(raw);
  if (bytes === null) {
    return "Unknown";
  }
  if (zeroMeansUnknown && bytes === 0n) {
    return "Unknown";
  }
  const units: ReadonlyArray<readonly [string, bigint]> = [
    ["TiB", TIB],
    ["GiB", GIB],
    ["MiB", MIB],
    ["KiB", KIB],
  ];
  for (const [label, scale] of units) {
    if (bytes >= scale) {
      const whole = bytes / scale;
      const frac = ((bytes % scale) * 100n) / scale;
      return `${whole.toString()}.${frac.toString().padStart(2, "0")} ${label}`;
    }
  }
  return `${bytes.toString()} B`;
}

export function formatExactBytesStr(
  raw: string | number | null | undefined
): string {
  const bytes = parseByteString(raw);
  if (bytes === null) {
    return "Unknown";
  }
  return `${bytes.toString()} B`;
}

export function formatFinite(
  value: number | null | undefined,
  digits = 4
): string {
  if (value === null || value === undefined || !Number.isFinite(value)) {
    return "—";
  }
  return value.toFixed(digits);
}

export function shortDigest(
  digest: string | null | undefined,
  prefix = 12
): string {
  if (!digest) {
    return "—";
  }
  if (digest.length <= prefix + 4) {
    return digest;
  }
  return `${digest.slice(0, prefix)}...`;
}

let requestCounter = 0;

export function nextRequestId(): number {
  requestCounter += 1;
  return requestCounter;
}

export function parseNonNegativeIntString(raw: string): string | null {
  const trimmed = raw.trim();
  if (trimmed === "") {
    return "0";
  }
  if (!/^\d+$/.test(trimmed)) {
    return null;
  }
  return trimmed;
}
