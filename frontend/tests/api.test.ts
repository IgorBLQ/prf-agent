import { describe, expect, it, vi } from "vitest";
import { AskError, ask } from "@/lib/api";
import { approved } from "./fixtures";

describe("ask", () => {
  it("posts the question and returns the answer", async () => {
    const fetch = vi.fn().mockResolvedValue(Response.json(approved));
    vi.stubGlobal("fetch", fetch);

    await expect(ask("Quantos acidentes?")).resolves.toEqual(approved);

    const [url, init] = fetch.mock.calls[0];
    expect(url).toBe("/api/chat");
    expect(init.method).toBe("POST");
    expect(JSON.parse(init.body)).toEqual({ question: "Quantos acidentes?" });
  });

  it.each([
    [422, "entre 1 e 500 caracteres"],
    [502, "A API do agente não respondeu"],
    [504, "A API do agente não respondeu"],
    [500, "erro 500"],
  ])("explains a %i", async (status, message) => {
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue(new Response("{}", { status })));

    const failure = ask("Q");

    await expect(failure).rejects.toBeInstanceOf(AskError);
    await expect(failure).rejects.toThrow(message);
  });

  it("explains a server that is down", async () => {
    vi.stubGlobal("fetch", vi.fn().mockRejectedValue(new TypeError("Failed to fetch")));

    await expect(ask("Q")).rejects.toThrow("Não foi possível falar com o servidor");
  });

  it("lets a cancel through", async () => {
    const cancel = new DOMException("cancelled", "AbortError");
    vi.stubGlobal("fetch", vi.fn().mockRejectedValue(cancel));

    await expect(ask("Q")).rejects.toBe(cancel);
  });
});
