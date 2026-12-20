# Design: Powerplant RUL console

**Who it is for.** An airline's powerplant engineering team: the maintenance planner deciding which engines
go to the shop and when, the reliability engineer checking why an estimate moved, and the ML engineer who
owns the models behind it. **Its job:** show which engines are running out of life, show why the model
thinks so, and make the model's own health (registry, gate, shadow, drift) as visible as the engines'.

**Where the look comes from.** Engine-indicating displays (EICAS/ECAM) and engine trend-monitoring plots,
which this audience reads every day. That gives a dark slate instrument surface and a fixed, meaningful
colour code, and every colour below has exactly one job.

## Palette (dark only: an operations display)

| Token     | Hex       | Job                                                                              |
| --------- | --------- | -------------------------------------------------------------------------------- |
| `plate`   | `#121a20` | App background                                                                   |
| `panel`   | `#1a252d` | Panels, tables, plots                                                            |
| `panel-2` | `#22303a` | Hover rows, inputs, inset readouts                                               |
| `rule`    | `#33434e` | Borders, gridlines                                                               |
| `text`    | `#e8edf0` | Status text, values (14.2:1 on `panel`)                                          |
| `muted`   | `#9aabb5` | Secondary text, axis labels (7.0:1 on `panel`)                                   |
| `cyan`    | `#5fd4e6` | The champion's estimate, links, focus (EICAS: advisory and labels)               |
| `magenta` | `#e589e5` | The challenger in shadow, targets and thresholds being compared (EICAS: targets) |
| `amber`   | `#f0b429` | Caution: inside the planning window, drift warnings, gate fail                   |
| `red`     | `#ff7a6e` | Warning: critical life left, drift alerts, envelope breach                       |
| `green`   | `#6ddc94` | Normal: healthy, gate pass, drift ok                                             |
| `white`   | `#ffffff` | The truth line, where an outcome is known                                        |

Never colour for decoration: if it is cyan it is the champion; if it is magenta it is the challenger.

## Type

- **B612** (Airbus's open cockpit-display face, built for legibility at a glance): numbers, readouts,
  headings, engine serials. Always `tabular-nums`.
- **Atkinson Hyperlegible Next**: body text, explanations, table text. Same legibility-first intent, made
  for reading rather than glancing.
- Scale: 12 / 14 / 16 / 20 / 28 / 44 px. Sentence case everywhere, no all-caps labels, no letter-spaced
  eyebrows.

## Layout

- A left rail (Fleet, Models, Monitoring, Evaluation), persona switcher at its foot.
- **The one bold element is the RUL tape on the Fleet page**: a horizontal scale of remaining cycles, 0 to
  125+, with every in-service engine placed on it as a tick. The planning window (≤ 30 cycles) is shaded
  amber and the critical half red, so the planner's question ("who is inside the window?") is answered before
  reading a number. Everything else stays quiet: tables, hairlines, small multiples.
- Plots follow trend-monitoring conventions: cycles on x, champion cyan solid, challenger magenta dashed,
  truth white, threshold amber dotted. Axes labelled in plain words.
- Left aligned throughout; numbers right aligned in tables.

## Components

- Panels: 1px `rule` border, 6px radius, no shadows.
- Bands: a small square swatch plus the word (critical, plan, watch, healthy), never colour alone.
- Gate checks: pass/fail word plus candidate vs reference value.
- Buttons: cyan outline for primary actions, filled only for the one irreversible action on a page
  (promote, schedule maintenance).
- Focus: 2px cyan outline, 2px offset. Motion: none except the tape markers easing to new positions
  when data refreshes, disabled under `prefers-reduced-motion`.
