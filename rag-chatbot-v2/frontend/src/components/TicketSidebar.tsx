"use client";

import { useState } from "react";

import { ACTION_LABEL, STATUS_LABEL } from "@/lib/format";
import type { Ticket } from "@/lib/types";

interface Props {
  mine: Ticket[];
  queue: Ticket[];
  canApprove: boolean;
  selectedId: string | null;
  onSelect: (ticket: Ticket) => void;
}

function Row({ ticket, selected, onSelect }: { ticket: Ticket; selected: boolean; onSelect: (t: Ticket) => void }) {
  return (
    <li>
      <button type="button" className="ticket-row" aria-pressed={selected} data-status={ticket.status} onClick={() => onSelect(ticket)}>
        <span className="ticket-title">{ticket.title}</span>
        <span className="ticket-meta">
          {ACTION_LABEL[ticket.action_type]} · {STATUS_LABEL[ticket.status]}
        </span>
      </button>
    </li>
  );
}

export function TicketSidebar({ mine, queue, canApprove, selectedId, onSelect }: Props) {
  const [tab, setTab] = useState<"mine" | "pending">("mine");
  const active = canApprove && tab === "pending" ? queue : mine;
  return (
    <aside className="rail" aria-label="Requests">
      <div className="tabs" role="tablist">
        <button role="tab" type="button" aria-selected={tab === "mine"} onClick={() => setTab("mine")}>
          My requests{mine.length ? ` (${mine.length})` : ""}
        </button>
        {canApprove ? (
          <button role="tab" type="button" aria-selected={tab === "pending"} onClick={() => setTab("pending")}>
            To approve{queue.length ? ` (${queue.length})` : ""}
          </button>
        ) : null}
      </div>
      {active.length ? (
        <ul className="tickets">
          {active.map((t) => (
            <Row key={t.id} ticket={t} selected={t.id === selectedId} onSelect={onSelect} />
          ))}
        </ul>
      ) : (
        <p className="muted pad">{tab === "pending" && canApprove ? "Nothing is waiting for approval." : "Requests you make will appear here."}</p>
      )}
    </aside>
  );
}
