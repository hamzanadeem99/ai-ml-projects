"use client";

import { useId, useState } from "react";

import { ACTION_LABEL, STATUS_LABEL, formatValue, humanize } from "@/lib/format";
import type { Decision, Ticket } from "@/lib/types";

interface Props {
  ticket: Ticket;
  canApprove: boolean;
  busy?: boolean;
  onDecide: (decision: Decision, comment: string) => void;
}

const ORDER_ROWS: [string, string][] = [
  ["id", "Order"], ["product", "Product"], ["billing", "Billing"], ["amount", "Paid"], ["days_since_purchase", "Days since purchase"],
  ["refunded_amount", "Already refunded"], ["status", "Status"],
];

export function ApprovalCard({ ticket, canApprove, busy = false, onDecide }: Props) {
  const [comment, setComment] = useState("");
  const [showJson, setShowJson] = useState(false);
  const commentId = useId();
  const { draft } = ticket;
  const waiting = ticket.status === "pending_approval";
  const order = draft.order as Record<string, unknown> | null | undefined;

  return (
    <article className="slip" data-risk={ticket.risk} data-status={ticket.status} aria-label={`${ACTION_LABEL[ticket.action_type]}: ${ticket.title}`}>
      <header>
        <p className="slip-status">{STATUS_LABEL[ticket.status]}</p>
        <h3>{ticket.title}</h3>
        <p className="risk">
          {ACTION_LABEL[ticket.action_type]} · Risk: <strong>{ticket.risk}</strong>
        </p>
      </header>

      <dl className="fields">
        {Object.entries(draft.fields).map(([name, value]) => (
          <div key={name}>
            <dt>{humanize(name)}</dt>
            <dd>{formatValue(value)}</dd>
          </div>
        ))}
      </dl>

      {order ? (
        <section aria-label="Order details">
          <h4>Order on file</h4>
          <dl className="fields">
            {ORDER_ROWS.filter(([key]) => order[key] !== undefined).map(([key, label]) => (
              <div key={key}>
                <dt>{label}</dt>
                <dd>{key === "amount" || key === "refunded_amount" ? `${formatValue(order[key])} ${formatValue(order.currency)}` : formatValue(order[key])}</dd>
              </div>
            ))}
          </dl>
        </section>
      ) : null}

      {draft.policy_note ? (
        <section aria-label="Policy">
          <h4>Policy</h4>
          <p className="policy">{draft.policy_note.text}</p>
          <ul className="policy-sources">
            {draft.policy_note.citations.map((c) => (
              <li key={c.id}>{[c.title, c.section].filter(Boolean).join(" › ")}</li>
            ))}
          </ul>
        </section>
      ) : null}

      <details>
        <summary>Why this was drafted</summary>
        <p>{draft.context.question}</p>
        {draft.context.retrieval ? (
          <p className="muted">
            {draft.context.retrieval.answered
              ? "The documents answered the question."
              : `No reliable answer was found in the documents (${draft.context.retrieval.abstain_reason ?? "no match"}, confidence ${draft.context.retrieval.confidence.toFixed(2)}).`}
          </p>
        ) : null}
      </details>

      {draft.email ? (
        <details>
          <summary>Email to {draft.email.to}</summary>
          <pre className="mono">{`Subject: ${draft.email.subject}\n\n${draft.email.body}`}</pre>
        </details>
      ) : null}

      <button type="button" className="quiet small" aria-expanded={showJson} onClick={() => setShowJson((v) => !v)}>
        {showJson ? "Hide JSON" : "View as JSON"}
      </button>
      {showJson ? <pre className="mono json">{JSON.stringify(draft, null, 2)}</pre> : null}

      <footer>
        {waiting && canApprove ? (
          <>
            <label htmlFor={commentId}>Comment (optional)</label>
            <textarea id={commentId} rows={2} maxLength={500} value={comment} onChange={(e) => setComment(e.target.value)} disabled={busy} />
            <div className="decision">
              <button type="button" className="primary" disabled={busy} onClick={() => onDecide("approve", comment)}>
                Approve
              </button>
              <button type="button" className="quiet danger" disabled={busy} onClick={() => onDecide("reject", comment)}>
                Reject
              </button>
            </div>
          </>
        ) : waiting ? (
          <p className="muted">An approver needs to review this request. Nothing has been sent.</p>
        ) : (
          <p className="muted">
            {ticket.decision
              ? `${ticket.decision.decision === "approve" ? "Approved" : "Rejected"} by ${ticket.decision.approver_id}${ticket.decision.comment ? `: ${ticket.decision.comment}` : ""}`
              : STATUS_LABEL[ticket.status]}
          </p>
        )}
      </footer>
    </article>
  );
}
