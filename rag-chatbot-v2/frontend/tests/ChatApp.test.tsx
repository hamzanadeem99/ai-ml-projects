import { render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";

import { ChatApp } from "@/components/ChatApp";
import type { StreamEvent, Ticket } from "@/lib/types";

import { ANSWER_EVENTS, makeTicket, sseStream } from "./fixtures";
import { installBackend, json, sse, type Route } from "./server";

const CONFIG = { app_name: "Acme Assistant", welcome_message: "Ask about Acme.", requires_key: false, max_question_chars: 2000, version: "0.3.0" };
const ME = (can_approve: boolean) => ({ id: "key:alice", name: "api-key", groups: ["all"], can_approve });

function backend(opts: { me?: unknown; config?: unknown; stream?: StreamEvent[]; tickets?: Ticket[]; extra?: Route[] } = {}) {
  return installBackend([
    ...(opts.extra ?? []), // overrides come first: the first matching route wins
    { path: "/api/ui/config", handler: () => json(opts.config ?? CONFIG) },
    { path: "/api/me", handler: () => json(opts.me ?? ME(false)) },
    { path: "/api/tickets", handler: () => json({ tickets: opts.tickets ?? [] }) },
    { method: "POST", path: "/api/chat/stream", handler: () => sse(sseStream(opts.stream ?? ANSWER_EVENTS)) },
  ]);
}

const ask = async (text: string) => {
  await userEvent.type(screen.getByLabelText("Your message"), `${text}{Enter}`);
};

beforeEach(() => window.sessionStorage.clear());
afterEach(() => vi.unstubAllGlobals());

describe("ChatApp", () => {
  it("shows the client's welcome text, answers with footnotes, and keeps the thread for follow-ups", async () => {
    const calls = backend();
    render(<ChatApp />);
    expect(await screen.findByText("Ask about Acme.")).toBeInTheDocument();
    expect(screen.getByRole("heading", { name: "Acme Assistant" })).toBeInTheDocument();

    await ask("How many days of annual leave?");
    expect(await screen.findByText(/Full-time employees receive 24 days/, { selector: ".a" })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Source 1" })).toBeInTheDocument();

    await ask("And for sick leave?");
    await waitFor(() => expect(calls.filter((c) => c.url.pathname === "/api/chat/stream")).toHaveLength(2));
    const bodies = calls.filter((c) => c.url.pathname === "/api/chat/stream").map((c) => c.body);
    expect(bodies[0]).toEqual({ message: "How many days of annual leave?" });
    expect(bodies[1]).toEqual({ message: "And for sick leave?", thread_id: "thread-0000000001" });
  });

  it("lets an approver approve a drafted refund and shows the result", async () => {
    const ticket = makeTicket();
    const executed = makeTicket({ status: "executed", decision: { decision: "approve", approver_id: "key:alice", comment: "ok", decided_at: "t" } });
    let decided = false;
    const calls = installBackend([
      { path: "/api/ui/config", handler: () => json(CONFIG) },
      { path: "/api/me", handler: () => json(ME(true)) },
      { path: "/api/tickets", handler: (req) => json({ tickets: new URL(req.url).searchParams.get("scope") === "pending" ? (decided ? [] : [ticket]) : [decided ? executed : ticket] }) },
      {
        method: "POST", path: "/api/chat/stream",
        handler: () => sse(sseStream([
          { type: "approval_required", ticket, can_approve: true },
          { type: "done", thread_id: ticket.thread_id, status: "awaiting_approval", trace_id: null },
        ])),
      },
      { method: "POST", path: "/api/actions/approve", handler: () => { decided = true; return json({ status: "executed", message: "Done. Refund RF-5001 for 100.00 USD on ORD-1042 was processed.", ticket: executed }); } },
    ]);
    render(<ChatApp />);
    await screen.findByText("Ask about Acme.");
    await ask("Refund $100 for ORD-1042");

    const card = await screen.findByRole("article", { name: /Refund: Refund 100.00 for ORD-1042/ });
    expect(screen.getByLabelText("Your message")).toBeDisabled(); // the conversation waits for the decision
    await userEvent.type(within(card).getByLabelText(/Comment/), "ok");
    await userEvent.click(within(card).getByRole("button", { name: "Approve" }));

    expect(await screen.findByText(/Refund RF-5001 for 100.00 USD/)).toBeInTheDocument();
    const post = calls.find((c) => c.url.pathname === "/api/actions/approve")!;
    expect(post.body).toEqual({ thread_id: ticket.thread_id, action_id: ticket.id, decision: "approve", comment: "ok" });
    await waitFor(() => expect(screen.getByLabelText("Your message")).toBeEnabled());
    expect(within(screen.getByRole("article")).getByText("Approved by key:alice: ok")).toBeInTheDocument();
  });

  it("shows a requester who cannot approve that nothing was sent, with no buttons", async () => {
    const ticket = makeTicket();
    backend({ me: ME(false), stream: [{ type: "approval_required", ticket, can_approve: false }, { type: "done", thread_id: ticket.thread_id, status: "awaiting_approval", trace_id: null }], tickets: [ticket] });
    render(<ChatApp />);
    await screen.findByText("Ask about Acme.");
    await ask("Refund $100 for ORD-1042");
    expect(await screen.findByText(/An approver needs to review this request/)).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Approve" })).not.toBeInTheDocument();
    expect(screen.queryByRole("tab", { name: /To approve/ })).not.toBeInTheDocument();
    expect(await screen.findByRole("button", { name: /Refund 100.00 for ORD-1042/ })).toBeInTheDocument(); // in "My requests"
  });

  it("collects missing details by asking, then sends the answer in the same thread", async () => {
    const calls = backend({
      stream: [
        { type: "need_info", action_type: "request_leave", title: "Request leave", questions: [{ field: "start_date", question: "What date should the leave start?" }], collected: { days: "4" } },
        { type: "done", thread_id: "thread-0000000009", status: "awaiting_input", trace_id: null },
      ],
    });
    render(<ChatApp />);
    await screen.findByText("Ask about Acme.");
    await ask("Request leave for 4 days");
    expect(await screen.findByText("What date should the leave start?")).toBeInTheDocument();
    expect(screen.getByPlaceholderText("Type your answer")).toBeInTheDocument();
    await ask("2026-12-30");
    await waitFor(() => expect(calls.filter((c) => c.url.pathname === "/api/chat/stream")).toHaveLength(2));
    expect(calls.filter((c) => c.url.pathname === "/api/chat/stream")[1]!.body).toEqual({ message: "2026-12-30", thread_id: "thread-0000000009" });
  });

  it("asks for an access key when the server needs one, then sends it on every request", async () => {
    const calls = backend({ config: { ...CONFIG, requires_key: true } });
    render(<ChatApp />);
    await userEvent.type(await screen.findByLabelText("Access key"), "k-secret");
    await userEvent.click(screen.getByRole("button", { name: "Continue" }));
    expect(await screen.findByText("Ask about Acme.")).toBeInTheDocument();
    await ask("hello");
    await waitFor(() => expect(calls.some((c) => c.url.pathname === "/api/chat/stream")).toBe(true));
    expect(calls.filter((c) => c.url.pathname !== "/api/ui/config").every((c) => c.headers.get("x-api-key") === "k-secret")).toBe(true);
  });

  it("returns to the key prompt with a message when the key is rejected", async () => {
    backend({ config: { ...CONFIG, requires_key: true }, extra: [{ path: "/api/me", handler: () => json({ detail: "Invalid or missing API key" }, 401) }] });
    render(<ChatApp />);
    await userEvent.type(await screen.findByLabelText("Access key"), "wrong");
    await userEvent.click(screen.getByRole("button", { name: "Continue" }));
    expect(await screen.findByText("That access key was not accepted.")).toBeInTheDocument();
  });

  it("explains rate limits in plain language", async () => {
    backend({ extra: [{ method: "POST", path: "/api/chat/stream", handler: () => json({ detail: "x" }, 429, { "Retry-After": "12" }) }] });
    render(<ChatApp />);
    await screen.findByText("Ask about Acme.");
    await ask("hi");
    expect(await screen.findByText("Too many questions. Try again in 12 seconds.")).toBeInTheDocument();
  });

  it("restores the conversation after a reload", async () => {
    window.sessionStorage.setItem("agent_thread", "thread-0000000001");
    backend({
      extra: [{ path: "/api/threads/thread-0000000001", handler: () => json({ thread_id: "thread-0000000001", messages: [
        { id: "m1", role: "user", content: "How many days of leave?", kind: "text", citations: [], created_at: "t" },
        { id: "m2", role: "assistant", content: "24 days.", kind: "answer", citations: [], created_at: "t" },
      ], pending: null }) }],
    });
    render(<ChatApp />);
    expect(await screen.findByText("How many days of leave?")).toBeInTheDocument();
    expect(screen.getByText("24 days.")).toBeInTheDocument();
  });
});
