import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { RulTape } from "@/components/charts/RulTape";
import type { FleetEngine } from "@/lib/types";

const engine = (id: string, rul: number | null, band: FleetEngine["band"]): FleetEngine => ({
  id,
  aircraft: "N1101PM",
  position: 1,
  status: "in_service",
  last_cycle: 100,
  source: "FD001",
  removed_cycle: null,
  failure_cycle: null,
  rul,
  challenger_rul: null,
  rul_20_cycles_ago: null,
  band,
  open_alerts: 0,
  model_version: "2",
});

describe("RulTape", () => {
  it("places one labelled link per engine with an estimate", () => {
    render(
      <RulTape
        engines={[
          engine("ESN-10001", 12, "critical"),
          engine("ESN-10002", 140, "healthy"),
          engine("ESN-10003", null, "unknown"),
        ]}
        threshold={30}
        cap={125}
      />,
    );
    expect(screen.getByRole("group", { name: /2 in-service engines/ })).toBeTruthy();
    const links = screen.getAllByRole("link");
    expect(links).toHaveLength(2);
    expect(links[0]?.getAttribute("href")).toBe("/engines/ESN-10001");
    expect(links[0]?.getAttribute("aria-label")).toMatch(/about 12 cycles left, Critical/);
    // past the cap the estimate is clamped onto the tape, not dropped
    expect(links[1]?.getAttribute("aria-label")).toMatch(/about 140 cycles left, Healthy/);
  });
});
