"use client";

import { Fragment, type ReactNode, useRef } from "react";

import type { Citation, Message } from "@/lib/types";

const MARKER = /(\[\s*S\d+(?:\s*[,;]\s*S\d+)*\s*\])/gi;

/** Turns "[S1, S2]" markers into numbered footnote buttons. Every other character stays plain text. */
export function withCitations(text: string, numberById: Map<string, number>, onCite: (n: number) => void): ReactNode[] {
  return text.split(MARKER).map((part, index) => {
    if (!part) return null;
    if (!/^\[\s*S\d+/i.test(part)) return part;
    const numbers = (part.match(/S\d+/gi) ?? [])
      .map((id) => numberById.get(id.toUpperCase()))
      .filter((n): n is number => n !== undefined);
    if (!numbers.length) return null;
    return (
      <sup key={index} className="cites">
        {numbers.map((n, i) => (
          <Fragment key={n}>
            {i > 0 ? "," : ""}
            <button type="button" className="cite" aria-label={`Source ${n}`} onClick={() => onCite(n)}>
              {n}
            </button>
          </Fragment>
        ))}
      </sup>
    );
  });
}

export function Sources({ citations, innerRef, idPrefix }: { citations: Citation[]; innerRef: React.RefObject<HTMLDetailsElement | null>; idPrefix: string }) {
  if (!citations.length) return null;
  return (
    <details className="sources" ref={innerRef}>
      <summary>Sources ({citations.length})</summary>
      <ol>
        {citations.map((c, i) => (
          <li key={c.id} id={`${idPrefix}-src-${i + 1}`} tabIndex={-1}>
            <span className="src-title">{[c.title, c.section].filter(Boolean).join(" › ")}</span>{" "}
            <span className="src-file">({c.page ? `${c.doc_id}, page ${c.page}` : c.doc_id})</span>
            <p className="snippet">{c.snippet}</p>
          </li>
        ))}
      </ol>
    </details>
  );
}

const LABEL: Partial<Record<Message["kind"], string>> = { refusal: "Not answered", tool_result: "Looked up", action_result: "Result" };

export function AssistantMessage({ message }: { message: Message }) {
  const details = useRef<HTMLDetailsElement>(null);
  const numberById = new Map(message.citations.map((c, i) => [c.id, i + 1]));
  const openSource = (n: number) => {
    if (details.current) details.current.open = true;
    document.getElementById(`${message.id}-src-${n}`)?.focus();
  };

  if (message.kind === "answer" || message.kind === "text") {
    return (
      <div className="answer">
        <p className="a">{withCitations(message.content, numberById, openSource)}</p>
        <Sources citations={message.citations} innerRef={details} idPrefix={message.id} />
      </div>
    );
  }
  return (
    <div className="notice" data-kind={message.kind}>
      <p className="notice-title">{LABEL[message.kind]}</p>
      <p className="notice-body">{message.content}</p>
    </div>
  );
}
