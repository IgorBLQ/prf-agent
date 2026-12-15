// @vitest-environment node
import { beforeEach, describe, expect, it, vi } from "vitest";
import { POST } from "@/app/api/chat/route";
import { GET } from "@/app/api/health/route";

function question(): Request {
  return new Request("http://web/api/chat", { method: "POST", body: '{"question":"Q"}' });
}

beforeEach(() => {
  vi.stubEnv("API_URL", "http://backend:8000");
});

describe("POST /api/chat", () => {
  it("forwards the body to API_URL and the reply back", async () => {
    const fetch = vi.fn().mockResolvedValue(Response.json({ status: "approved" }));
    vi.stubGlobal("fetch", fetch);

    const response = await POST(question());

    expect(fetch.mock.calls[0][0]).toBe("http://backend:8000/chat");
    expect(fetch.mock.calls[0][1].body).toBe('{"question":"Q"}');
    expect(response.status).toBe(200);
    expect(await response.json()).toEqual({ status: "approved" });
  });

  it("keeps the status of a refused question", async () => {
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue(new Response("{}", { status: 422 })));

    expect((await POST(question())).status).toBe(422);
  });

  it("gives 502 when the backend is down", async () => {
    vi.stubGlobal("fetch", vi.fn().mockRejectedValue(new TypeError("fetch failed")));

    const response = await POST(question());

    expect(response.status).toBe(502);
    expect(await response.json()).toEqual({ detail: "cannot reach http://backend:8000" });
  });

  it("gives 504 when the backend takes longer than API_TIMEOUT_MS", async () => {
    vi.stubEnv("API_TIMEOUT_MS", "10");
    vi.stubGlobal("fetch", (_url: string, init: RequestInit) => {
      return new Promise((_resolve, reject) => {
        init.signal?.addEventListener("abort", () => reject(init.signal?.reason));
      });
    });

    expect((await POST(question())).status).toBe(504);
  });
});

describe("GET /api/health", () => {
  it.each([200, 503])("passes on a %i from the backend", async (status) => {
    const fetch = vi.fn().mockResolvedValue(Response.json({ status: "x" }, { status }));
    vi.stubGlobal("fetch", fetch);

    const response = await GET();

    expect(fetch.mock.calls[0][0]).toBe("http://backend:8000/health");
    expect(response.status).toBe(status);
    expect(await response.json()).toEqual({ web: "ok", backend: { status: "x" } });
  });

  it("gives 503 when the backend is down", async () => {
    vi.stubGlobal("fetch", vi.fn().mockRejectedValue(new TypeError("fetch failed")));

    expect((await GET()).status).toBe(503);
  });
});
