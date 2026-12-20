import type { Band } from "./types";

export const BAND_LABEL: Record<Band, string> = {
  critical: "Critical",
  plan: "Plan now",
  watch: "Watch",
  healthy: "Healthy",
  unknown: "No estimate",
  removed: "Removed",
  failed: "Ran to failure",
};

export const BAND_COLOR: Record<Band, string> = {
  critical: "var(--color-red)",
  plan: "var(--color-amber)",
  watch: "var(--color-cyan)",
  healthy: "var(--color-green)",
  unknown: "var(--color-muted)",
  removed: "var(--color-muted)",
  failed: "var(--color-muted)",
};

export function cycles(n: number | null | undefined, digits = 0): string {
  if (n === null || n === undefined || Number.isNaN(n)) return "–";
  return n.toFixed(digits);
}

export function pct(n: number | null | undefined, digits = 0): string {
  if (n === null || n === undefined) return "–";
  return `${(n * 100).toFixed(digits)}%`;
}

export function when(iso: string | number | null | undefined): string {
  if (iso === null || iso === undefined) return "–";
  const d = new Date(iso);
  return d.toLocaleString("en-US", { month: "short", day: "numeric", hour: "2-digit", minute: "2-digit" });
}

/** "s11_slope30" -> "s11 slope over 30 cycles" */
export function featureLabel(f: string): string {
  if (f === "baseline") return "Fleet average";
  if (f === "cycle") return "Cycles flown";
  const m = f.match(/^(s\d+)(?:_(mean|std|slope)(\d+))?$/);
  if (m) {
    const [, s, kind, w] = m;
    if (!kind) return `${s} now`;
    return `${s} ${kind === "mean" ? "average" : kind === "std" ? "spread" : "trend"} over ${w} cycles`;
  }
  const r = f.match(/^regime(\d+)_share$/);
  if (r) return `Share of cycles at condition ${Number(r[1]) + 1}`;
  return f;
}

/** Plain names for the C-MAPSS sensors the models keep (Saxena et al. 2008, table 2). */
export const SENSOR_NAME: Record<string, string> = {
  s2: "LPC outlet temperature",
  s3: "HPC outlet temperature",
  s4: "LPT outlet temperature",
  s7: "HPC outlet pressure",
  s8: "Fan speed",
  s9: "Core speed",
  s11: "HPC outlet static pressure",
  s12: "Fuel flow to Ps30 ratio",
  s13: "Corrected fan speed",
  s14: "Corrected core speed",
  s15: "Bypass ratio",
  s17: "Bleed enthalpy",
  s20: "HPT coolant bleed",
  s21: "LPT coolant bleed",
};

export function kindName(kind: string | undefined | null): string {
  if (kind === "lgbm") return "gradient-boosted trees";
  if (kind === "cnn") return "1D CNN";
  if (kind === "linear") return "ridge baseline";
  return "–";
}
