// @vitest-environment node
import { createServer, type IncomingMessage, type Server } from "node:http";
import type { AddressInfo } from "node:net";

import { NextRequest } from "next/server";

import { GET, POST } from "@/app/api/[...path]/route";

let server: Server;
let seen: { url: string; headers: IncomingMessage["headers"] }[] = [];
let releaseSecondChunk: () => void = () => {};

beforeAll(async () => {
  server = createServer((req, res) => {
    seen.push({ url: req.url ?? "", headers: req.headers });
    if (req.url === "/chat/stream") {
      res.writeHead(200, { "Content-Type": "text/event-stream", "Cache-Control": "no-cache, no-transform", "X-Thread-Id": "t-1" });
      res.write("event: status\ndata: {\"first\":true}\n\n");
      new Promise<void>((resolve) => (releaseSecondChunk = resolve)).then(() => {
        res.write("event: done\ndata: {\"second\":true}\n\n");
        res.end();
      });
      return;
    }
    res.writeHead(200, { "Content-Type": "application/json" });
    res.end(JSON.stringify({ ok: true, key: req.headers["x-api-key"] ?? null }));
  });
  await new Promise<void>((resolve) => server.listen(0, "127.0.0.1", resolve));
  process.env.BACKEND_URL = `http://127.0.0.1:${(server.address() as AddressInfo).port}`;
});
afterAll(() => new Promise<void>((resolve) => server.close(() => resolve())));
beforeEach(() => {
  seen = [];
  delete process.env.BACKEND_API_KEY;
});

const call = (handler: typeof GET, path: string, init?: RequestInit) =>
  handler(new NextRequest(`http://localhost:3000/api/${path}`, init as never), { params: Promise.resolve({ path: path.split("?")[0]!.split("/") }) });

describe("API proxy", () => {
  it("streams the response through chunk by chunk instead of buffering it", async () => {
    const response = await call(POST, "chat/stream", { method: "POST", body: JSON.stringify({ message: "hi" }), headers: { "Content-Type": "application/json" } });
    expect(response.headers.get("content-type")).toBe("text/event-stream");
    expect(response.headers.get("x-thread-id")).toBe("t-1");
    const reader = response.body!.getReader();
    const first = new TextDecoder().decode((await reader.read()).value);
    expect(first).toContain('"first":true'); // arrives while the upstream response is still open
    releaseSecondChunk();
    const second = new TextDecoder().decode((await reader.read()).value);
    expect(second).toContain('"second":true');
  });

  it("forwards the query string and the caller's key", async () => {
    const response = await call(GET, "tickets?scope=pending", { headers: { "X-API-Key": "k-user" } });
    expect(await response.json()).toEqual({ ok: true, key: "k-user" });
    expect(seen[0]!.url).toBe("/tickets?scope=pending");
  });

  it("can keep the backend key on the server for single-tenant deployments", async () => {
    process.env.BACKEND_API_KEY = "server-side-key";
    expect(await (await call(GET, "me")).json()).toEqual({ ok: true, key: "server-side-key" });
    expect(await (await call(GET, "me", { headers: { "X-API-Key": "caller" } })).json()).toEqual({ ok: true, key: "caller" });
  });

  it.each(["metrics", "docs", "openapi.json", "v1/chat", "healthz", "tickets/a/b", "../metrics"])("never exposes %s", async (path) => {
    const response = await call(GET, path);
    expect(response.status).toBe(404);
    expect(seen).toHaveLength(0); // the backend was not even contacted
  });

  it("reports an unreachable backend as 502 with a readable message", async () => {
    const saved = process.env.BACKEND_URL;
    process.env.BACKEND_URL = "http://127.0.0.1:1";
    const response = await call(GET, "me");
    process.env.BACKEND_URL = saved;
    expect(response.status).toBe(502);
    expect(await response.json()).toEqual({ detail: "The assistant service is unreachable." });
  });
});
