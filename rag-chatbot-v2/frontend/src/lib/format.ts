import type { Ticket } from "./types";

export const humanize = (field: string): string => {
  const text = field.replace(/_/g, " ");
  return text.charAt(0).toUpperCase() + text.slice(1);
};

export const formatValue = (value: unknown): string =>
  value === null || value === undefined || value === "" ? "—" : typeof value === "object" ? JSON.stringify(value) : String(value);

export const STATUS_LABEL: Record<Ticket["status"], string> = {
  pending_approval: "Waiting for approval",
  approved: "Approved",
  rejected: "Rejected",
  executed: "Done",
  failed: "Failed",
};

export const ACTION_LABEL: Record<Ticket["action_type"], string> = {
  escalate_ticket: "Escalation",
  request_leave: "Leave request",
  refund: "Refund",
  order_status: "Order status",
  ticket_status: "Ticket status",
};

export const describeError = (status: number | undefined, message: string, retryAfter?: number): string => {
  if (status === 401) return "Your access key was not accepted. Enter it again to continue.";
  if (status === 429) return `Too many questions. Try again in ${retryAfter ?? 60} seconds.`;
  if (status === 503) return "The assistant is temporarily unavailable. Try again in a minute.";
  if (status === 403 || status === 404 || status === 409) return message;
  return "Something went wrong. Please try again.";
};
