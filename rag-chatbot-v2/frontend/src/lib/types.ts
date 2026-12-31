import type { components } from "./api-types";

type Schemas = components["schemas"];

// Everything below comes from the backend's OpenAPI schema (see `npm run gen:api`), so a change to a
// Pydantic model on the server is a compile error here until the UI handles it.
export type StreamEvent = Schemas["StreamEvent"];
export type EventOf<T extends StreamEvent["type"]> = Extract<StreamEvent, { type: T }>;
export type Ticket = Schemas["TicketOut"];
export type TicketDetail = Schemas["TicketDetail"];
export type Message = Schemas["MessageOut"];
export type Citation = Schemas["CitationRef"];
export type ThreadOut = Schemas["ThreadOut"];
export type Me = Schemas["MeResponse"];
export type ApproveResponse = Schemas["ApproveResponse"];
export type TicketDraft = Schemas["TicketDraft"];

export type Decision = "approve" | "reject";
export type TicketScope = "mine" | "pending";

/** `/ui/config` is a plain UI helper endpoint that is not part of the OpenAPI schema. */
export interface UiConfig {
  app_name: string;
  welcome_message: string;
  requires_key: boolean;
  max_question_chars: number;
  version: string;
}
