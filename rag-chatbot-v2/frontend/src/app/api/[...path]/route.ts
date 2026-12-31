import type { NextRequest } from "next/server";

export const runtime = "nodejs";
export const dynamic = "force-dynamic";

/** Only these backend paths are reachable from the browser. Docs, metrics and the raw RAG endpoints are not. */
const ALLOWED = [/^chat\/stream$/, /^actions\/approve$/, /^tickets(\/[\w-]+)?$/, /^threads\/[\w-]+$/, /^me$/, /^ui\/(config|theme\.css)$/];
const HOP_BY_HOP = new Set(["connection", "keep-alive", "proxy-authenticate", "proxy-authorization", "te", "trailer", "transfer-encoding", "upgrade", "host", "content-length", "accept-encoding"]);

type Context = { params: Promise<{ path: string[] }> };

async function proxy(request: NextRequest, { params }: Context): Promise<Response> {
  const { path } = await params;
  const joined = path.join("/");
  if (!ALLOWED.some((pattern) => pattern.test(joined))) {
    return Response.json({ detail: "Not found" }, { status: 404 });
  }

  const backend = (process.env.BACKEND_URL ?? "http://127.0.0.1:8000").replace(/\/$/, "");
  const target = new URL(`${backend}/${path.map(encodeURIComponent).join("/")}`);
  target.search = request.nextUrl.search;

  const headers = new Headers();
  request.headers.forEach((value, name) => {
    if (!HOP_BY_HOP.has(name.toLowerCase())) headers.set(name, value);
  });
  // single-tenant deployments can keep the backend key on the server instead of asking every user for it
  if (process.env.BACKEND_API_KEY && !headers.has("x-api-key")) headers.set("x-api-key", process.env.BACKEND_API_KEY);

  try {
    const upstream = await fetch(target, {
      method: request.method,
      headers,
      body: request.method === "GET" || request.method === "HEAD" ? undefined : request.body,
      // @ts-expect-error Node's fetch needs `duplex` to stream a request body
      duplex: "half",
      redirect: "manual",
      signal: request.signal,
    });
    const out = new Headers();
    upstream.headers.forEach((value, name) => {
      if (!HOP_BY_HOP.has(name.toLowerCase()) && name.toLowerCase() !== "content-encoding") out.set(name, value);
    });
    return new Response(upstream.body, { status: upstream.status, headers: out });
  } catch {
    return Response.json({ detail: "The assistant service is unreachable." }, { status: 502 });
  }
}

export { proxy as GET, proxy as POST };
