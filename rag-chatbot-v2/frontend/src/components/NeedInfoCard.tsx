import type { EventOf } from "@/lib/types";

export function NeedInfoCard({ event, resolved }: { event: EventOf<"need_info">; resolved: boolean }) {
  return (
    <section className="needs" data-resolved={resolved} aria-label="Details needed">
      <h3>{resolved ? "Details provided" : "I need a few details"}</h3>
      <ul>
        {event.questions.map((q) => (
          <li key={q.field}>{q.question}</li>
        ))}
      </ul>
      {resolved ? null : <p className="muted">Answer in the message box below. Nothing is sent until you approve it.</p>}
    </section>
  );
}
