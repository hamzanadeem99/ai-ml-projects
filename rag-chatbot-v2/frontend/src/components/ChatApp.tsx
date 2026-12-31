"use client";

import { type FormEvent, type KeyboardEvent, useCallback, useEffect, useMemo, useRef, useState } from "react";

import { createAgentClient } from "@/lib/client";
import type { UiConfig } from "@/lib/types";
import { useAgent } from "@/lib/useAgent";

import { AccessGate } from "./AccessGate";
import { ApprovalCard } from "./ApprovalCard";
import { AssistantMessage } from "./Message";
import { NeedInfoCard } from "./NeedInfoCard";
import { TicketSidebar } from "./TicketSidebar";

const KEY_NAME = "agent_key";
const DEFAULT_CONFIG: UiConfig = { app_name: "Support Assistant", welcome_message: "", requires_key: false, max_question_chars: 2000, version: "" };

function Workspace({ config, keyRef, onUnauthorized }: { config: UiConfig; keyRef: { current: string }; onUnauthorized: () => void }) {
  const client = useMemo(() => createAgentClient({ getKey: () => keyRef.current }), [keyRef]);
  const storage = useMemo(() => (typeof window === "undefined" ? undefined : window.sessionStorage), []);
  const { state, me, mine, queue, selected, setSelected, send, decide, reset } = useAgent(client, { onUnauthorized, storage });
  const [text, setText] = useState("");
  const logRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    logRef.current?.scrollTo?.({ top: logRef.current.scrollHeight });
  }, [state.items.length, state.steps.length]);

  const submit = useCallback(
    (event?: FormEvent) => {
      event?.preventDefault();
      const message = text.trim();
      if (!message || state.busy || state.awaiting === "approval") return;
      setText("");
      void send(message);
    },
    [text, state.busy, state.awaiting, send],
  );
  const onKey = (event: KeyboardEvent<HTMLTextAreaElement>) => {
    if (event.key === "Enter" && !event.shiftKey && !event.nativeEvent.isComposing) {
      event.preventDefault();
      submit();
    }
  };

  const canApprove = me?.can_approve ?? false;
  const placeholder = state.awaiting === "input" ? "Type your answer" : state.awaiting === "approval" ? "Approve or reject the request above" : "Ask a question or describe what you need";

  return (
    <div className="shell">
      <TicketSidebar mine={mine} queue={queue} canApprove={canApprove} selectedId={selected?.id ?? null} onSelect={setSelected} />
      <main className="chat">
        <header className="bar">
          <h1>{config.app_name}</h1>
          <div className="who">
            {me ? <span>{canApprove ? "Approver" : "Requester"}</span> : null}
            <button type="button" className="quiet" onClick={reset}>
              New chat
            </button>
          </div>
        </header>

        {selected ? (
          <section className="detail" aria-label="Request details">
            <button type="button" className="quiet small" onClick={() => setSelected(null)}>
              Close
            </button>
            <ApprovalCard
              key={selected.id + selected.status}
              ticket={selected}
              canApprove={canApprove && selected.status === "pending_approval"}
              onDecide={(decision, comment) => void decide(selected, decision, comment)}
            />
          </section>
        ) : null}

        <div className="log" role="log" aria-label="Conversation" ref={logRef}>
          {state.items.length === 0 && config.welcome_message ? <p className="welcome">{config.welcome_message}</p> : null}
          {state.items.map((item) => {
            switch (item.kind) {
              case "user":
                return (
                  <section className="turn" key={item.id}>
                    <p className="q">{item.text}</p>
                  </section>
                );
              case "assistant":
                return <AssistantMessage key={item.id} message={item.message} />;
              case "need_info":
                return <NeedInfoCard key={item.id} event={item.event} resolved={item.resolved} />;
              case "approval":
                return (
                  <ApprovalCard
                    key={item.id}
                    ticket={item.ticket}
                    canApprove={item.canApprove}
                    busy={item.state === "deciding"}
                    onDecide={(decision, comment) => void decide(item.ticket, decision, comment)}
                  />
                );
              case "error":
                return (
                  <p className="error" role="alert" key={item.id}>
                    {item.text}
                  </p>
                );
            }
          })}
          {state.busy ? (
            <p className="status" role="status">
              {state.steps.at(-1) ?? "Working on it…"}
            </p>
          ) : null}
        </div>

        <form className="composer" onSubmit={submit}>
          <label className="sr-only" htmlFor="message">
            Your message
          </label>
          <textarea id="message" rows={1} maxLength={config.max_question_chars} value={text} placeholder={placeholder} onChange={(e) => setText(e.target.value)} onKeyDown={onKey} disabled={state.awaiting === "approval"} />
          <button type="submit" className="primary" disabled={state.busy || state.awaiting === "approval" || !text.trim()}>
            Send
          </button>
        </form>
        <p className="footnote">Answers come from your documents and can still be wrong. Nothing is sent to another system without approval.</p>
      </main>
    </div>
  );
}

export function ChatApp() {
  const keyRef = useRef("");
  const [config, setConfig] = useState<UiConfig | null>(null);
  const [key, setKey] = useState("");
  const [gateMessage, setGateMessage] = useState<string>();

  useEffect(() => {
    const saved = window.sessionStorage.getItem(KEY_NAME) ?? "";
    keyRef.current = saved;
    setKey(saved);
    createAgentClient({ getKey: () => keyRef.current })
      .uiConfig()
      .then((value) => {
        setConfig(value);
        document.title = value.app_name;
      })
      .catch(() => setConfig(DEFAULT_CONFIG));
  }, []);

  const onUnauthorized = useCallback(() => {
    keyRef.current = "";
    window.sessionStorage.removeItem(KEY_NAME);
    setKey("");
    setGateMessage("That access key was not accepted.");
  }, []);

  if (!config) return <p className="status pad">Loading…</p>;
  if (config.requires_key && !key) {
    return (
      <div className="gate-page">
        <h1>{config.app_name}</h1>
        <AccessGate
          message={gateMessage}
          onSubmit={(value) => {
            keyRef.current = value;
            window.sessionStorage.setItem(KEY_NAME, value);
            setGateMessage(undefined);
            setKey(value);
          }}
        />
      </div>
    );
  }
  return <Workspace config={config} keyRef={keyRef} onUnauthorized={onUnauthorized} />;
}
