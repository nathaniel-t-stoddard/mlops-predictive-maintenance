"use client";

import Link from "next/link";
import { BAND_COLOR, BAND_LABEL } from "@/lib/format";
import type { FleetEngine } from "@/lib/types";

const W = 1000;
const PAD_L = 16;
const PAD_R = 40;
const AXIS_Y = 132;
const TICK_H = 16;
const ROW = 19;

/**
 * Every in-service engine on one scale of remaining cycles. The planning window (≤ threshold) is shaded amber,
 * its critical half red, so "who is inside the window?" is answered before reading a number. Engines that
 * would overlap stack upwards; each tick is a link to the engine.
 */
export function RulTape({ engines, threshold, cap }: { engines: FleetEngine[]; threshold: number; cap: number }) {
  const placed = engines
    .filter((e) => e.rul !== null)
    .sort((a, b) => (a.rul ?? 0) - (b.rul ?? 0))
    .map((e) => ({ e, x: x(Math.min(e.rul ?? 0, cap), cap) }));
  const levels: number[] = []; // last x used at each stacking level
  const items = placed.map(({ e, x: px }) => {
    let level = levels.findIndex((last) => px - last >= 7);
    if (level === -1) {
      level = levels.length;
      levels.push(px);
    } else levels[level] = px;
    return { e, x: px, y: AXIS_Y - 6 - level * ROW };
  });
  const height = AXIS_Y + 42;
  const top = Math.min(...items.map((i) => i.y), AXIS_Y - 40) - TICK_H - 8;
  const ticks = [0, 25, 50, 75, 100, cap];
  return (
    <figure className="m-0">
      {/* biome-ignore lint/a11y/useSemanticElements: an SVG cannot be a fieldset; group exposes the engine links inside */}
      <svg
        viewBox={`0 ${top} ${W} ${height - top}`}
        className="block w-full"
        role="group"
        aria-label={`Remaining useful life of ${items.length} in-service engines, from 0 to ${cap} or more cycles`}
      >
        <rect
          x={x(0, cap)}
          y={top}
          width={x(threshold / 2, cap) - x(0, cap)}
          height={AXIS_Y - top}
          fill="var(--color-red)"
          opacity={0.13}
        />
        <rect
          x={x(threshold / 2, cap)}
          y={top}
          width={x(threshold, cap) - x(threshold / 2, cap)}
          height={AXIS_Y - top}
          fill="var(--color-amber)"
          opacity={0.11}
        />
        <line
          x1={x(threshold, cap)}
          x2={x(threshold, cap)}
          y1={top}
          y2={AXIS_Y}
          stroke="var(--color-amber)"
          strokeDasharray="2 3"
        />
        <text x={x(threshold, cap) + 6} y={top + 14} fill="var(--color-amber)" fontSize={13}>
          Planning window: {threshold} cycles
        </text>
        <line x1={PAD_L} x2={W - PAD_R} y1={AXIS_Y} y2={AXIS_Y} stroke="var(--color-rule)" />
        {ticks.map((t) => (
          <g key={t}>
            <line x1={x(t, cap)} x2={x(t, cap)} y1={AXIS_Y} y2={AXIS_Y + 5} stroke="var(--color-rule)" />
            <text
              x={x(t, cap)}
              y={AXIS_Y + 20}
              textAnchor="middle"
              fill="var(--color-muted)"
              fontSize={12}
              className="num"
            >
              {t === cap ? `${cap}+` : t}
            </text>
          </g>
        ))}
        <text x={x(cap, cap)} y={AXIS_Y + 35} textAnchor="middle" fill="var(--color-muted)" fontSize={11}>
          cycles
        </text>
        {items.map(({ e, x: px, y }) => (
          <Link
            key={e.id}
            href={`/engines/${e.id}`}
            aria-label={`${e.id} on ${e.aircraft}: about ${Math.round(e.rul ?? 0)} cycles left, ${BAND_LABEL[e.band]}`}
          >
            <g className="tape-tick" style={{ transform: `translateX(${px}px)` }}>
              <title>{`${e.id} · ${e.aircraft} #${e.position}: ${Math.round(e.rul ?? 0)} cycles`}</title>
              <rect x={-2.5} y={y - TICK_H} width={5} height={TICK_H} rx={1} fill={BAND_COLOR[e.band]} />
              {e.status === "maintenance_scheduled" ? (
                <rect
                  x={-4.5}
                  y={y - TICK_H - 2}
                  width={9}
                  height={TICK_H + 4}
                  rx={2}
                  fill="none"
                  stroke="var(--color-text)"
                />
              ) : null}
            </g>
          </Link>
        ))}
      </svg>
      <figcaption className="mt-2 flex flex-wrap gap-x-5 gap-y-1 text-muted text-xs">
        <span>Each mark is one engine, placed by the champion model's estimate.</span>
        <span className="inline-flex items-center gap-1.5">
          <span aria-hidden className="inline-block h-3 w-2 rounded-[2px] border border-text" />
          Shop visit scheduled
        </span>
      </figcaption>
    </figure>
  );
}

function x(rul: number, cap: number): number {
  return PAD_L + (rul / cap) * (W - PAD_L - PAD_R);
}
