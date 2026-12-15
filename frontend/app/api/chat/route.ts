// Forwards questions to the FastAPI backend. Going through the Next.js server keeps the browser
// on one origin (no CORS) and lets API_URL change at run time, as docker compose needs.

const apiUrl = () => process.env.API_URL ?? "http://localhost:8000";
const timeout = () => Number(process.env.API_TIMEOUT_MS ?? 300_000);

export async function POST(request: Request): Promise<Response> {
  const body = await request.text();
  try {
    const response = await fetch(`${apiUrl()}/chat`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body,
      signal: AbortSignal.timeout(timeout()),
    });
    return new Response(await response.text(), {
      status: response.status,
      headers: { "content-type": "application/json" },
    });
  } catch (error) {
    const timedOut = error instanceof DOMException && error.name === "TimeoutError";
    return Response.json(
      { detail: timedOut ? "the backend took too long" : `cannot reach ${apiUrl()}` },
      { status: timedOut ? 504 : 502 },
    );
  }
}
