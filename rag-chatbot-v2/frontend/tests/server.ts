import { vi } from "vitest";

export interface Route {
  method?: string;
  path: string | RegExp;
  handler: (request: Request, body: unknown) => Response | Promise<Response>;
}

export interface Call {
  url: URL;
  method: string;
  headers: Headers;
  body: any;
}

export const json = (body: unknown, status = 200, headers: Record<string, string> = {}) =>
  new Response(JSON.stringify(body), { status, headers: { "Content-Type": "application/json", ...headers } });

export const sse = (stream: ReadableStream<Uint8Array>) =>
  new Response(stream, { headers: { "Content-Type": "text/event-stream" } });

/** Replaces fetch with a scripted backend and records every call. */
export function installBackend(routes: Route[]): Call[] {
  const calls: Call[] = [];
  vi.stubGlobal("fetch", async (input: RequestInfo | URL, init?: RequestInit) => {
    const request = input instanceof Request ? input : new Request(input, init);
    const url = new URL(request.url);
    const body = request.method === "POST" ? await request.clone().json().catch(() => null) : null;
    calls.push({ url, method: request.method, headers: request.headers, body });
    const route = routes.find(
      (r) => (r.method ?? "GET") === request.method && (typeof r.path === "string" ? url.pathname === r.path : r.path.test(url.pathname)),
    );
    return route ? route.handler(request, body) : json({ detail: "Not found" }, 404);
  });
  return calls;
}
