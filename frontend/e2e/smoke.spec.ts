import { expect, type Page, test } from "@playwright/test";

// Runs against a seeded stack (make up, or make db seed dev-api dev-web). Assertions avoid states a
// reviewer can change by hand (scheduled shop visits, acknowledged alerts, promotions).
async function asPersona(page: Page, username: string, path = "/") {
  // Browser errors end up in the CI log, so a page that fails to render says why.
  page.on("pageerror", (e) => console.error(`[pageerror] ${path}: ${e.message}`));
  page.on("console", (m) => m.type() === "error" && console.error(`[console] ${path}: ${m.text()}`));
  await page.addInitScript((u) => window.localStorage.setItem("pdm.persona", u), username);
  await page.goto(path);
}

test("the fleet page places every in-service engine on the tape", async ({ page }) => {
  await asPersona(page, "dwhitfield", "/fleet");
  await expect(page.getByRole("heading", { name: "Fleet remaining life" })).toBeVisible();
  const tape = page.getByRole("group", { name: /Remaining useful life of \d+ in-service engines/ });
  await expect(tape).toBeVisible();
  await expect(tape.getByRole("link").first()).toBeVisible();
  await page.getByRole("button", { name: "All in service" }).click();
  await expect(page.getByRole("link", { name: /^ESN-\d{5}$/ }).first()).toBeVisible();
});

test("an engine page explains its estimate and adds up", async ({ page }) => {
  await asPersona(page, "dwhitfield", "/fleet");
  await page.getByRole("button", { name: "All in service" }).click();
  await page
    .getByRole("link", { name: /^ESN-\d{5}$/ })
    .first()
    .click();
  await expect(page.getByRole("heading", { name: "Remaining life, cycle by cycle" })).toBeVisible();
  await expect(page.getByRole("heading", { name: "Why this estimate" })).toBeVisible();
  await expect(page.getByText(/All effects together give/)).toBeVisible();
  await expect(page.getByRole("button", { name: "Schedule shop visit" })).toBeVisible();
});

test("the models page shows champion and shadow, and hides promotion from planners", async ({ page }) => {
  await asPersona(page, "tortega", "/models");
  await expect(page.getByRole("heading", { name: "Champion" })).toBeVisible();
  await expect(page.getByRole("heading", { name: /Shadow: v\d+ and v\d+ on the same cycles/ })).toBeVisible();
  await page.getByLabel("Persona").selectOption("dwhitfield");
  await expect(page.getByRole("button", { name: /^Promote v\d+ to champion$/ })).toHaveCount(0);
});

test("monitoring and evaluation load", async ({ page }) => {
  await asPersona(page, "praman", "/monitoring");
  await expect(page.getByRole("heading", { name: "Model monitoring" })).toBeVisible();
  await page.getByRole("link", { name: "Evaluation" }).click();
  await expect(page.getByRole("heading", { name: "Evaluation" })).toBeVisible();
  await expect(page.getByText(/Accuracy on the official test sets|No evaluation report yet/)).toBeVisible();
});

test("an unknown engine says so", async ({ page }) => {
  await asPersona(page, "dwhitfield", "/engines/ESN-00000");
  await expect(page.getByText("Unknown engine").first()).toBeVisible();
});
