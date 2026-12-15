import { expect, test } from "@playwright/test";
import { approved } from "../tests/fixtures";

// The API is mocked in the browser: no backend, no Ollama.

test("ask an example question, see the answer and its trace", async ({ page }) => {
  let body: unknown;
  await page.route("**/api/chat", async (route) => {
    body = route.request().postDataJSON();
    await route.fulfill({ json: approved });
  });
  await page.goto("/");

  await page.getByRole("button", { name: "Quantos acidentes houve em 2019?" }).click();

  await expect(page.getByText(approved.answer)).toBeVisible();
  await expect(page.getByText("Conferida pelo revisor")).toBeVisible();
  expect(body).toEqual({ question: "Quantos acidentes houve em 2019?" });

  await page.getByText("Rastro: 6 passos, 1 chamada de ferramenta").click();

  await expect(page.locator(".trace > li")).toHaveCount(6);
  await expect(page.locator(".trace > li").nth(2)).toContainText('query({"years":[2019]})');
  await expect(page.locator(".trace > li").last()).toContainText("approved: 2 numbers checked");
});

test("a backend that is down gives a message and a retry", async ({ page }) => {
  let calls = 0;
  await page.route("**/api/chat", async (route) => {
    calls += 1;
    await route.fulfill(calls === 1 ? { status: 502, json: {} } : { json: approved });
  });
  await page.goto("/");

  await page.getByLabel("Sua pergunta").fill("Quantos acidentes?");
  await page.getByRole("button", { name: "Perguntar" }).click();
  await expect(page.getByText("A API do agente não respondeu")).toBeVisible();

  await page.getByRole("button", { name: "Tentar de novo" }).click();

  await expect(page.getByText(approved.answer)).toBeVisible();
});
