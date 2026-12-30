const API_URL = process.env.RAG_API_URL ?? "http://127.0.0.1:8000";

/** Passes the question to the Python API, so the browser only ever talks to this site. */
export async function POST(request: Request): Promise<Response> {
  let upstream: Response;
  try {
    upstream = await fetch(`${API_URL}/api/ask`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: await request.text(),
      signal: request.signal,
    });
  } catch (error) {
    if (request.signal.aborted) return new Response(null, { status: 499 });
    console.error("RAG API unreachable", error);
    return Response.json({ message: "Can't reach the RAG API. Is `rag serve` running?" }, { status: 502 });
  }
  if (!upstream.ok) {
    console.error("RAG API returned", upstream.status, await upstream.text());
    return Response.json(
      { message: "Search failed. The `rag serve` window shows why." },
      { status: 502 },
    );
  }
  return new Response(upstream.body, {
    headers: { "content-type": "text/event-stream", "cache-control": "no-cache, no-transform" },
  });
}
