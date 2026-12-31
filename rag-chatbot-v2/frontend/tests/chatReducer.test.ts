import { chatReducer, initialState, type ChatState } from "@/lib/chatReducer";
import type { StreamEvent } from "@/lib/types";

import { ANSWER_EVENTS, makeTicket } from "./fixtures";

const run = (state: ChatState, events: StreamEvent[]) =>
  events.reduce((s, event, i) => chatReducer(s, { type: "event", event, id: `e${i}` }), state);

describe("chatReducer", () => {
  it("builds a conversation from a streamed answer and remembers the thread", () => {
    let state = chatReducer(initialState, { type: "user_sent", text: "How many days?", id: "u1" });
    expect(state.busy).toBe(true);
    state = run(state, ANSWER_EVENTS.slice(0, 2));
    expect(state.steps).toEqual(["Understood this as a question about our policies or documents."]);
    expect(state.items.map((i) => i.kind)).toEqual(["user", "assistant"]);
    state = run(state, ANSWER_EVENTS.slice(2));
    expect(state).toMatchObject({ busy: false, threadId: "thread-0000000001", awaiting: "none", steps: [] });
  });

  it("waits for the user when details are missing, and marks the questions resolved on the next message", () => {
    let state = chatReducer(initialState, { type: "user_sent", text: "Request leave", id: "u1" });
    state = run(state, [
      { type: "need_info", action_type: "request_leave", title: "Request leave", questions: [{ field: "start_date", question: "What date?" }], collected: {} },
      { type: "done", thread_id: "t", status: "awaiting_input", trace_id: null },
    ]);
    expect(state.awaiting).toBe("input");
    state = chatReducer(state, { type: "user_sent", text: "Monday", id: "u2" });
    expect(state.items.find((i) => i.kind === "need_info")).toMatchObject({ resolved: true });
  });

  it("shows an approval card and blocks new messages until it is decided", () => {
    const ticket = makeTicket();
    let state = run(chatReducer(initialState, { type: "user_sent", text: "Refund", id: "u1" }), [
      { type: "approval_required", ticket, can_approve: true },
      { type: "done", thread_id: ticket.thread_id, status: "awaiting_approval", trace_id: null },
    ]);
    expect(state.awaiting).toBe("approval");
    state = chatReducer(state, { type: "decision_started", ticketId: ticket.id });
    expect(state.items.find((i) => i.kind === "approval")).toMatchObject({ state: "deciding" });

    const done = makeTicket({ status: "executed" });
    state = chatReducer(state, { type: "decision_finished", ticket: done, message: "Done. Refund RF-5001 was processed.", id: "r1", at: "now" });
    expect(state.awaiting).toBe("none");
    expect(state.items.find((i) => i.kind === "approval")).toMatchObject({ state: "decided", ticket: { status: "executed" } });
    expect(state.items.at(-1)).toMatchObject({ kind: "assistant", message: { kind: "action_result", content: "Done. Refund RF-5001 was processed." } });
  });

  it("returns a failed decision to the pending state and tells the user", () => {
    const ticket = makeTicket();
    let state = run(initialState, [{ type: "approval_required", ticket, can_approve: true }]);
    state = chatReducer(state, { type: "decision_started", ticketId: ticket.id });
    state = chatReducer(state, { type: "decision_failed", ticketId: ticket.id, text: "Someone else already decided.", id: "x" });
    expect(state.items.find((i) => i.kind === "approval")).toMatchObject({ state: "pending" });
    expect(state.items.at(-1)).toMatchObject({ kind: "error", text: "Someone else already decided." });
  });

  it("shows server errors and stream failures as errors and stops the busy state", () => {
    const failed = chatReducer(chatReducer(initialState, { type: "user_sent", text: "x", id: "u" }), { type: "stream_failed", text: "The connection failed.", id: "f" });
    expect(failed.busy).toBe(false);
    expect(failed.items.at(-1)).toMatchObject({ kind: "error" });
    expect(run(initialState, [{ type: "error", code: "llm_unavailable", message: "Unavailable", retry_after: null }]).items[0]).toMatchObject({ kind: "error" });
  });

  it("restores a conversation, including a pending approval, after a page reload", () => {
    const ticket = makeTicket();
    const state = chatReducer(initialState, {
      type: "thread_restored",
      thread: {
        thread_id: ticket.thread_id,
        messages: [
          { id: "m1", role: "user", content: "Refund", kind: "text", citations: [], created_at: "t" },
          { id: "m2", role: "assistant", content: "Okay", kind: "answer", citations: [], created_at: "t" },
        ],
        pending: { type: "approval_required", ticket, can_approve: false },
      },
    });
    expect(state.items.map((i) => i.kind)).toEqual(["user", "assistant", "approval"]);
    expect(state).toMatchObject({ awaiting: "approval", threadId: ticket.thread_id });
  });

  it("starts over on reset", () => {
    expect(chatReducer(run(initialState, ANSWER_EVENTS), { type: "reset" })).toEqual(initialState);
  });
});
