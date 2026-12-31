import { ApiError, createAgentClient } from "@/lib/client";
import type { StreamEvent } from "@/lib/types";

import { ANSWER_EVENTS, makeTicket, sseStream } from "./fixtures";
import { installBackend, json, sse } from "./server";

afterEach(() => vi.unstubAllGlobals());

const client = (key = "k-1") => createAgentClient({ getKey: () => key, baseUrl: "http://localhost:3000/api" });

describe("agent client", () => {
  it("streams typed events and sends the access key and thread id", async () => {
    const calls = installBackend([{ method: "POST", path: "/api/chat/stream", handler: () => sse(sseStream(ANSWER_EVENTS)) }]);
    const seen: StreamEvent[] = [];
    await client().streamChat({ message: "How many days?", threadId: "thread-0000000001" }, (event) => seen.push(event));
    expect(seen.map((e) => e.type)).toEqual(["status", "answer", "done"]);
    expect(calls[0]!.headers.get("x-api-key")).toBe("k-1");
    expect(calls[0]!.body).toEqual({ message: "How many days?", thread_id: "thread-0000000001" });
  });

  it("omits the key header when there is none, and the thread id for a new conversation", async () => {
    const calls = installBackend([{ method: "POST", path: "/api/chat/stream", handler: () => sse(sseStream(ANSWER_EVENTS)) }]);
    await client("").streamChat({ message: "hi" }, () => {});
    expect(calls[0]!.headers.get("x-api-key")).toBeNull();
    expect(calls[0]!.body).toEqual({ message: "hi" });
  });

  it("turns HTTP failures into ApiError with the server's message and retry hint", async () => {
    installBackend([{ method: "POST", path: "/api/chat/stream", handler: () => json({ detail: "Too many questions." }, 429, { "Retry-After": "12" }) }]);
    const error = await client().streamChat({ message: "x" }, () => {}).catch((e: unknown) => e);
    expect(error).toBeInstanceOf(ApiError);
    expect(error).toMatchObject({ status: 429, message: "Too many questions.", retryAfter: 12 });
  });

  it("sends approvals with an explicit comment and returns the typed result", async () => {
    const ticket = makeTicket({ status: "executed" });
    const calls = installBackend([{ method: "POST", path: "/api/actions/approve", handler: () => json({ status: "executed", message: "Done.", ticket }) }]);
    const result = await client().approve({ thread_id: ticket.thread_id, action_id: ticket.id, decision: "approve" });
    expect(result.status).toBe("executed");
    expect(calls[0]!.body).toEqual({ thread_id: ticket.thread_id, action_id: ticket.id, decision: "approve", comment: "" });
  });

  it("lists tickets by scope and surfaces authorization errors", async () => {
    const calls = installBackend([
      { path: "/api/tickets", handler: (req) => (new URL(req.url).searchParams.get("scope") === "pending" ? json({ detail: "Only approvers can see requests waiting for approval." }, 403) : json({ tickets: [makeTicket()] })) },
    ]);
    expect((await client().tickets("mine"))).toHaveLength(1);
    expect(calls[0]!.url.search).toBe("?scope=mine");
    await expect(client().tickets("pending")).rejects.toMatchObject({ status: 403 });
  });
});
