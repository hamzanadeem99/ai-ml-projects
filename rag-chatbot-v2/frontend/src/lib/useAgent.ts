"use client";

import { useCallback, useEffect, useReducer, useRef, useState } from "react";

import { type AgentClient, ApiError } from "./client";
import { chatReducer, initialState } from "./chatReducer";
import { describeError } from "./format";
import type { Decision, Me, Ticket } from "./types";

const THREAD_KEY = "agent_thread";
const newId = (): string => globalThis.crypto?.randomUUID?.() ?? `${Date.now()}-${Math.random().toString(16).slice(2)}`;

export interface UseAgentOptions {
  onUnauthorized?: () => void;
  storage?: Pick<Storage, "getItem" | "setItem" | "removeItem">;
}

export function useAgent(client: AgentClient, { onUnauthorized, storage }: UseAgentOptions = {}) {
  const [state, dispatch] = useReducer(chatReducer, initialState);
  const [me, setMe] = useState<Me | null>(null);
  const [mine, setMine] = useState<Ticket[]>([]);
  const [queue, setQueue] = useState<Ticket[]>([]);
  const [selected, setSelected] = useState<Ticket | null>(null);
  const abort = useRef<AbortController | null>(null);
  const live = useRef({ state, me });
  live.current = { state, me };

  const handle = useCallback(
    (error: unknown): string => {
      if (error instanceof ApiError) {
        if (error.status === 401) onUnauthorized?.();
        return describeError(error.status, error.message, error.retryAfter);
      }
      return describeError(undefined, "");
    },
    [onUnauthorized],
  );

  const refresh = useCallback(async () => {
    try {
      setMine(await client.tickets("mine"));
      if (live.current.me?.can_approve) setQueue(await client.tickets("pending"));
    } catch {
      /* the sidebar is optional: the chat keeps working without it */
    }
  }, [client]);

  // who am I, then restore the conversation (the agent's memory lives on the server)
  useEffect(() => {
    let cancelled = false;
    (async () => {
      try {
        const who = await client.me();
        if (cancelled) return;
        live.current.me = who;
        setMe(who);
        const threadId = storage?.getItem(THREAD_KEY);
        if (threadId) {
          try {
            dispatch({ type: "thread_restored", thread: await client.thread(threadId) });
          } catch {
            storage?.removeItem(THREAD_KEY);
          }
        }
        await refresh();
      } catch (error) {
        if (!cancelled) handle(error);
      }
    })();
    return () => {
      cancelled = true;
    };
  }, [client, storage, refresh, handle]);

  useEffect(() => {
    if (state.threadId) storage?.setItem(THREAD_KEY, state.threadId);
  }, [state.threadId, storage]);

  const send = useCallback(
    async (text: string) => {
      dispatch({ type: "user_sent", text, id: newId() });
      const controller = new AbortController();
      abort.current = controller;
      try {
        await client.streamChat(
          { message: text, threadId: live.current.state.threadId, signal: controller.signal },
          (event) => dispatch({ type: "event", event, id: newId() }),
        );
      } catch (error) {
        if (!controller.signal.aborted) dispatch({ type: "stream_failed", text: handle(error), id: newId() });
      } finally {
        void refresh();
      }
    },
    [client, handle, refresh],
  );

  const decide = useCallback(
    async (ticket: Ticket, decision: Decision, comment: string) => {
      const inThisChat = live.current.state.threadId === ticket.thread_id;
      if (inThisChat) dispatch({ type: "decision_started", ticketId: ticket.id });
      try {
        const result = await client.approve({ thread_id: ticket.thread_id, action_id: ticket.id, decision, comment });
        if (inThisChat) {
          dispatch({ type: "decision_finished", ticket: result.ticket, message: result.message, id: newId(), at: new Date().toISOString() });
        }
        setSelected((current) => (current?.id === ticket.id ? result.ticket : current));
      } catch (error) {
        dispatch({ type: "decision_failed", ticketId: ticket.id, text: handle(error), id: newId() });
      } finally {
        void refresh();
      }
    },
    [client, handle, refresh],
  );

  const reset = useCallback(() => {
    abort.current?.abort();
    storage?.removeItem(THREAD_KEY);
    dispatch({ type: "reset" });
  }, [storage]);

  return { state, me, mine, queue, selected, setSelected, send, decide, reset, refresh };
}
