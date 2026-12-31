import type { Message, StreamEvent, Ticket } from "@/lib/types";

export const NOW = "2026-12-28T10:00:00+00:00";

export function makeTicket(overrides: Partial<Ticket> = {}): Ticket {
  return {
    id: "id00000001",
    thread_id: "thread-0000000001",
    action_type: "refund",
    title: "Refund 100.00 for ORD-1042",
    summary: "Refund 100.00 for ORD-1042",
    status: "pending_approval",
    risk: "high",
    requester_id: "key:alice",
    created_at: NOW,
    updated_at: NOW,
    decision: null,
    result: null,
    draft: {
      action_id: "id00000001",
      thread_id: "thread-0000000001",
      action_type: "refund",
      title: "Refund 100.00 for ORD-1042",
      summary: "Refund 100.00 for ORD-1042",
      fields: { order_id: "ORD-1042", amount: "100.00", reason: "the invoice was wrong" },
      risk: "high",
      requires_approval: true,
      email: null,
      policy_note: {
        text: "Annual plans can be refunded in full within 30 days of purchase [S1].",
        citations: [{ id: "S1", doc_id: "product_faq_atlas.md", title: "Atlas Platform Customer FAQ", section: "Plans and pricing", page: null, snippet: "Annual plans can be refunded in full within 30 days." }],
      },
      order: { id: "ORD-1042", product: "Atlas Business", billing: "annual", amount: "1188.00", currency: "USD", days_since_purchase: 12, refunded_amount: "0.00", status: "paid" },
      context: { question: "Refund $100 for ORD-1042", conversation: [], retrieval: null },
      created_at: NOW,
    },
    ...overrides,
  };
}

export function makeMessage(overrides: Partial<Message> = {}): Message {
  return { id: "m1", role: "assistant", content: "Full-time employees receive 24 days [S1].", kind: "answer", citations: [], created_at: NOW, ...overrides };
}

export const ANSWER_EVENTS: StreamEvent[] = [
  { type: "status", node: "router", message: "Understood this as a question about our policies or documents." },
  {
    type: "answer",
    answered: true,
    abstain_reason: null,
    confidence: 0.9,
    message: makeMessage({
      citations: [{ id: "S1", doc_id: "hr_leave_policy.md", title: "Leave and Time-Off Policy", section: "Annual leave", page: null, snippet: "Full-time employees receive 24 days of paid annual leave." }],
    }),
  },
  { type: "done", thread_id: "thread-0000000001", status: "completed", trace_id: null },
];

/** An SSE body split into awkward chunks, as a real network would deliver it. */
export function sseStream(events: StreamEvent[], chunkSize = 37): ReadableStream<Uint8Array> {
  const text = events.map((e) => `event: ${e.type}\ndata: ${JSON.stringify(e)}\n\n`).join("");
  const bytes = new TextEncoder().encode(text);
  let offset = 0;
  return new ReadableStream({
    pull(controller) {
      if (offset >= bytes.length) return controller.close();
      controller.enqueue(bytes.slice(offset, offset + chunkSize));
      offset += chunkSize;
    },
  });
}
