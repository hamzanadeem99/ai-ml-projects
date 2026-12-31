import type { EventOf, Message, StreamEvent, ThreadOut, Ticket } from "./types";

export type ChatItem =
  | { kind: "user"; id: string; text: string }
  | { kind: "assistant"; id: string; message: Message }
  | { kind: "need_info"; id: string; event: EventOf<"need_info">; resolved: boolean }
  | { kind: "approval"; id: string; ticket: Ticket; canApprove: boolean; state: "pending" | "deciding" | "decided" }
  | { kind: "error"; id: string; text: string };

export type Awaiting = "none" | "input" | "approval";

export interface ChatState {
  items: ChatItem[];
  threadId: string | null;
  busy: boolean;
  steps: string[];
  awaiting: Awaiting;
}

export const initialState: ChatState = { items: [], threadId: null, busy: false, steps: [], awaiting: "none" };

export type ChatAction =
  | { type: "user_sent"; text: string; id: string }
  | { type: "event"; event: StreamEvent; id: string }
  | { type: "stream_failed"; text: string; id: string }
  | { type: "decision_started"; ticketId: string }
  | { type: "decision_finished"; ticket: Ticket; message: string; id: string; at: string }
  | { type: "decision_failed"; ticketId: string; text: string; id: string }
  | { type: "thread_restored"; thread: ThreadOut }
  | { type: "reset" };

const resolveQuestions = (items: ChatItem[]): ChatItem[] =>
  items.map((item) => (item.kind === "need_info" && !item.resolved ? { ...item, resolved: true } : item));

function fromEvent(state: ChatState, event: StreamEvent, id: string): ChatState {
  switch (event.type) {
    case "status":
      return { ...state, steps: [...state.steps, event.message] };
    case "answer":
      return { ...state, items: [...state.items, { kind: "assistant", id, message: event.message }] };
    case "refusal":
    case "tool_result":
      return { ...state, items: [...state.items, { kind: "assistant", id, message: event.message }] };
    case "need_info":
      return { ...state, items: [...state.items, { kind: "need_info", id, event, resolved: false }] };
    case "approval_required":
      return {
        ...state,
        items: [...state.items, { kind: "approval", id, ticket: event.ticket, canApprove: event.can_approve, state: "pending" }],
      };
    case "error":
      return { ...state, items: [...state.items, { kind: "error", id, text: event.message }] };
    case "done":
      return {
        ...state,
        threadId: event.thread_id,
        busy: false,
        steps: [],
        awaiting: event.status === "awaiting_input" ? "input" : event.status === "awaiting_approval" ? "approval" : "none",
      };
  }
}

export function chatReducer(state: ChatState, action: ChatAction): ChatState {
  switch (action.type) {
    case "user_sent":
      return {
        ...state,
        items: [...resolveQuestions(state.items), { kind: "user", id: action.id, text: action.text }],
        busy: true,
        steps: [],
      };
    case "event":
      return fromEvent(state, action.event, action.id);
    case "stream_failed":
      return { ...state, busy: false, steps: [], items: [...state.items, { kind: "error", id: action.id, text: action.text }] };
    case "decision_started":
      return {
        ...state,
        items: state.items.map((item) =>
          item.kind === "approval" && item.ticket.id === action.ticketId ? { ...item, state: "deciding" } : item,
        ),
      };
    case "decision_finished": {
      const reply: Message = {
        id: action.id, role: "assistant", content: action.message, kind: "action_result", citations: [], created_at: action.at,
      };
      return {
        ...state,
        awaiting: "none",
        items: [
          ...state.items.map((item) =>
            item.kind === "approval" && item.ticket.id === action.ticket.id
              ? { ...item, ticket: action.ticket, state: "decided" as const }
              : item,
          ),
          { kind: "assistant", id: action.id, message: reply },
        ],
      };
    }
    case "decision_failed":
      return {
        ...state,
        items: [
          ...state.items.map((item) =>
            item.kind === "approval" && item.ticket.id === action.ticketId ? { ...item, state: "pending" as const } : item,
          ),
          { kind: "error", id: action.id, text: action.text },
        ],
      };
    case "thread_restored": {
      const items: ChatItem[] = action.thread.messages.map((message) =>
        message.role === "user"
          ? { kind: "user", id: message.id, text: message.content }
          : { kind: "assistant", id: message.id, message },
      );
      const pending = action.thread.pending;
      if (pending?.type === "need_info") {
        items.push({ kind: "need_info", id: `need-info-${action.thread.thread_id}`, event: pending, resolved: false });
      }
      if (pending?.type === "approval_required") {
        items.push({ kind: "approval", id: `approval-${pending.ticket.id}`, ticket: pending.ticket, canApprove: pending.can_approve, state: "pending" });
      }
      return {
        items, threadId: action.thread.thread_id, busy: false, steps: [],
        awaiting: pending?.type === "need_info" ? "input" : pending ? "approval" : "none",
      };
    }
    case "reset":
      return initialState;
  }
}
