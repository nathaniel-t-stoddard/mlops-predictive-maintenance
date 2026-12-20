import { describe, expect, it } from "vitest";
import { cycles, featureLabel, kindName, pct } from "@/lib/format";

describe("format", () => {
  it("names engineered features in plain words", () => {
    expect(featureLabel("cycle")).toBe("Cycles flown");
    expect(featureLabel("baseline")).toBe("Fleet average");
    expect(featureLabel("s11")).toBe("s11 now");
    expect(featureLabel("s11_slope30")).toBe("s11 trend over 30 cycles");
    expect(featureLabel("s4_mean5")).toBe("s4 average over 5 cycles");
    expect(featureLabel("s9_std15")).toBe("s9 spread over 15 cycles");
    expect(featureLabel("regime0_share")).toBe("Share of cycles at condition 1");
  });

  it("shows missing values as a dash, not zero", () => {
    expect(cycles(null)).toBe("–");
    expect(cycles(Number.NaN)).toBe("–");
    expect(cycles(12.6)).toBe("13");
    expect(pct(undefined)).toBe("–");
    expect(pct(0.054, 1)).toBe("5.4%");
    expect(kindName("lgbm")).toBe("gradient-boosted trees");
    expect(kindName(null)).toBe("–");
  });
});
