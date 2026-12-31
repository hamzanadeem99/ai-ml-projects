import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";

import { AssistantMessage } from "@/components/Message";

import { ANSWER_EVENTS, makeMessage } from "./fixtures";

const answer = ANSWER_EVENTS[1]!.type === "answer" ? ANSWER_EVENTS[1]!.message : makeMessage();

describe("AssistantMessage", () => {
  it("turns [S1] markers into numbered footnotes that open the matching source", async () => {
    render(<AssistantMessage message={answer} />);
    expect(screen.queryByText(/\[S1\]/)).not.toBeInTheDocument();
    const cite = screen.getByRole("button", { name: "Source 1" });
    expect(screen.getByText("Sources (1)").closest("details")).not.toHaveAttribute("open");
    await userEvent.click(cite);
    expect(screen.getByText("Sources (1)").closest("details")).toHaveAttribute("open");
    expect(screen.getByText(/Leave and Time-Off Policy › Annual leave/)).toBeInTheDocument();
    expect(document.activeElement).toHaveAttribute("id", "m1-src-1");
  });

  it("drops markers that point at no source and never renders markup from the server", () => {
    const hostile = makeMessage({ content: "<img src=x onerror=alert(1)> and <b>bold</b> [S9]", citations: [] });
    const { container } = render(<AssistantMessage message={hostile} />);
    expect(container.querySelector("img, b, script")).toBeNull();
    expect(container.textContent).toContain("<img src=x onerror=alert(1)>");
    expect(container.textContent).not.toContain("[S9]");
  });

  it("shows refusals and tool results as calm notices, not as answers", () => {
    const { rerender } = render(<AssistantMessage message={makeMessage({ kind: "refusal", content: "I can't help with that." })} />);
    expect(screen.getByText("Not answered")).toBeInTheDocument();
    rerender(<AssistantMessage message={makeMessage({ kind: "tool_result", content: "Order ORD-1042: paid." })} />);
    expect(screen.getByText("Looked up")).toBeInTheDocument();
    expect(screen.getByText("Order ORD-1042: paid.")).toBeInTheDocument();
  });
});
