// The web app is healthy when it can reach the backend; the backend's own checks come along.

export const dynamic = "force-dynamic";

export async function GET(): Promise<Response> {
  const apiUrl = process.env.API_URL ?? "http://localhost:8000";
  try {
    const response = await fetch(`${apiUrl}/health`, { signal: AbortSignal.timeout(5_000) });
    return Response.json(
      { web: "ok", backend: await response.json() },
      { status: response.status },
    );
  } catch {
    return Response.json({ web: "ok", backend: `cannot reach ${apiUrl}` }, { status: 503 });
  }
}
