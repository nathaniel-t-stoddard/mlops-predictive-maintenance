// Capture README screenshots from a seeded stack: pnpm screenshots (WEB_URL defaults to the compose port).
import { mkdir } from "node:fs/promises";
import { fileURLToPath } from "node:url";
import { chromium } from "@playwright/test";

const WEB = process.env.WEB_URL ?? "http://localhost:3105";
const OUT = fileURLToPath(new URL("../../docs/images/", import.meta.url)); // decodes spaces in the path
const ENGINE = process.env.ENGINE; // optional: a specific engine for the detail shot

const shots = [
  { name: "fleet", persona: "dwhitfield", path: "/fleet", act: (p) => p.getByRole("group").first().waitFor() },
  {
    name: "engine",
    persona: "praman",
    path: ENGINE ? `/engines/${ENGINE}` : "/fleet",
    act: async (p) => {
      if (!ENGINE)
        await p
          .getByRole("link", { name: /^ESN-\d{5}$/ })
          .first()
          .click();
      await p.getByRole("heading", { name: "Why this estimate" }).waitFor();
      await p.waitForTimeout(500);
    },
  },
  {
    name: "models",
    persona: "tortega",
    path: "/models",
    act: (p) => p.getByRole("heading", { name: /^Shadow:/ }).waitFor(),
  },
  {
    name: "monitoring",
    persona: "tortega",
    path: "/monitoring",
    act: (p) => p.getByRole("heading", { name: "Model monitoring" }).waitFor(),
  },
  {
    name: "evaluation",
    persona: "tortega",
    path: "/evaluation",
    act: (p) => p.getByText("Accuracy on the official test sets").waitFor(),
  },
];

await mkdir(OUT, { recursive: true });
const browser = await chromium.launch({ channel: process.env.CI ? undefined : "chrome" });
for (const s of shots) {
  const context = await browser.newContext({ viewport: { width: 1440, height: 900 }, deviceScaleFactor: 2 });
  await context.addInitScript((u) => window.localStorage.setItem("pdm.persona", u), s.persona);
  const page = await context.newPage();
  await page.goto(`${WEB}${s.path}`);
  await s.act(page);
  await page.screenshot({ path: `${OUT}${s.name}.png` });
  console.log(`docs/images/${s.name}.png`);
  await context.close();
}
await browser.close();
