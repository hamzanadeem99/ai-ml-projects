import createClient from "openapi-fetch";

import type { paths } from "./api-types";
import { parseSse } from "./sse";
import type {
  ApproveResponse,
  Decision,
  Me,
  StreamEvent,
  ThreadOut,
  Ticket,
  TicketDetail,
  TicketScope,
  UiConfig,
} from "./types";

export class ApiError extends Error {
  constructor(
    readonly status: number,
    message: string,
    readonly retryAfter?: number,
  ) {
    super(message);
    this.name = "ApiError";
  }
}

export interface StreamRequest {
  message: string;
  threadId?: string | null;
  signal?: AbortSignal;
}

export interface AgentClient {
  uiConfig(): Promise<UiConfig>;
  me(): Promise<Me>;
  streamChat(request: StreamRequest, onEvent: (event: StreamEvent) => void): Promise<void>;
  approve(body: { thread_id: string; action_id: string; decision: Decision; comment?: string }): Promise<ApproveResponse>;
  tickets(scope: TicketScope): Promise<Ticket[]>;
  ticket(id: string): Promise<TicketDetail>;
  thread(id: string): Promise<ThreadOut>;
}

interface Options {
  getKey: () => string;
  baseUrl?: string;
  fetchImpl?: typeof fetch;
}

async function failure(response: Response): Promise<ApiError> {
  let detail = `The server answered ${response.status}.`;
  try {
    const body = (await response.json()) as { detail?: unknown };
    if (typeof body.detail === "string") detail = body.detail;
  } catch {
    /* keep the generic message */
  }
  const retry = Number(response.headers.get("Retry-After"));
  return new ApiError(response.status, detail, Number.isFinite(retry) && retry > 0 ? retry : undefined);
}

export function createAgentClient({ getKey, baseUrl, fetchImpl }: Options): AgentClient {
  const root = (baseUrl ?? `${window.location.origin}/api`).replace(/\/$/, "");
  const doFetch: typeof fetch = (...args) => (fetchImpl ?? fetch)(...args);
  const api = createClient<paths>({ baseUrl: root, fetch: (request) => doFetch(request) });
  api.use({
    onRequest({ request }) {
      const key = getKey();
      if (key) request.headers.set("X-API-Key", key);
      return request;
    },
  });
  const headers = (): Record<string, string> => ({
    "Content-Type": "application/json",
    ...(getKey() ? { "X-API-Key": getKey() } : {}),
  });

  async function unwrap<T>(result: { data?: T; error?: unknown; response: Response }): Promise<T> {
    if (result.data !== undefined && result.response.ok) return result.data;
    throw await failure(result.response);
  }

  return {
    async uiConfig() {
      const response = await doFetch(`${root}/ui/config`);
      if (!response.ok) throw await failure(response);
      return (await response.json()) as UiConfig;
    },
    me: async () => unwrap(await api.GET("/me")),
    tickets: async (scope) => (await unwrap(await api.GET("/tickets", { params: { query: { scope } } }))).tickets,
    ticket: async (id) => unwrap(await api.GET("/tickets/{ticket_id}", { params: { path: { ticket_id: id } } })),
    thread: async (id) => unwrap(await api.GET("/threads/{thread_id}", { params: { path: { thread_id: id } } })),
    // the generated type marks defaulted fields as required, so the empty comment is sent explicitly
    approve: async (body) => unwrap(await api.POST("/actions/approve", { body: { ...body, comment: body.comment ?? "" } })),

    async streamChat({ message, threadId, signal }, onEvent) {
      const response = await doFetch(`${root}/chat/stream`, {
        method: "POST",
        headers: { ...headers(), Accept: "text/event-stream" },
        body: JSON.stringify({ message, ...(threadId ? { thread_id: threadId } : {}) }),
        signal,
      });
      if (!response.ok || !response.body) throw await failure(response);
      for await (const { data } of parseSse(response.body)) {
        onEvent(JSON.parse(data) as StreamEvent);
      }
    },
  };
}
