import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";

import { ApprovalCard } from "@/components/ApprovalCard";

import { makeTicket } from "./fixtures";

describe("ApprovalCard", () => {
  it("shows everything an approver needs: fields, order facts, policy and risk", () => {
    render(<ApprovalCard ticket={makeTicket()} canApprove onDecide={() => {}} />);
    expect(screen.getByRole("heading", { name: "Refund 100.00 for ORD-1042" })).toBeInTheDocument();
    expect(screen.getByText("high")).toBeInTheDocument();
    expect(screen.getByText("the invoice was wrong")).toBeInTheDocument();
    expect(screen.getByText("Days since purchase")).toBeInTheDocument();
    expect(screen.getByText(/refunded in full within 30 days/)).toBeInTheDocument();
    expect(screen.getByText("Atlas Platform Customer FAQ › Plans and pricing")).toBeInTheDocument();
    expect(screen.getByText("Waiting for approval")).toBeInTheDocument();
  });

  it("sends the decision with the optional comment", async () => {
    const onDecide = vi.fn();
    render(<ApprovalCard ticket={makeTicket()} canApprove onDecide={onDecide} />);
    await userEvent.type(screen.getByLabelText(/Comment/), "checked the invoice");
    await userEvent.click(screen.getByRole("button", { name: "Approve" }));
    expect(onDecide).toHaveBeenCalledWith("approve", "checked the invoice");
    await userEvent.click(screen.getByRole("button", { name: "Reject" }));
    expect(onDecide).toHaveBeenLastCalledWith("reject", "checked the invoice");
  });

  it("disables the buttons while a decision is being processed", () => {
    render(<ApprovalCard ticket={makeTicket()} canApprove busy onDecide={() => {}} />);
    expect(screen.getByRole("button", { name: "Approve" })).toBeDisabled();
    expect(screen.getByRole("button", { name: "Reject" })).toBeDisabled();
  });

  it("offers no buttons to someone who cannot approve, and says nothing was sent", () => {
    render(<ApprovalCard ticket={makeTicket()} canApprove={false} onDecide={() => {}} />);
    expect(screen.queryByRole("button", { name: "Approve" })).not.toBeInTheDocument();
    expect(screen.getByText(/An approver needs to review this request. Nothing has been sent./)).toBeInTheDocument();
  });

  it("shows who decided once the request is no longer pending", () => {
    const ticket = makeTicket({ status: "executed", decision: { decision: "approve", approver_id: "key:boss", comment: "ok", decided_at: "t" } });
    render(<ApprovalCard ticket={ticket} canApprove onDecide={() => {}} />);
    expect(screen.queryByRole("button", { name: "Approve" })).not.toBeInTheDocument();
    expect(screen.getByText("Approved by key:boss: ok")).toBeInTheDocument();
  });

  it("lets the approver inspect the exact JSON that will be sent", async () => {
    render(<ApprovalCard ticket={makeTicket()} canApprove onDecide={() => {}} />);
    expect(screen.queryByText(/"action_id"/)).not.toBeInTheDocument();
    await userEvent.click(screen.getByRole("button", { name: "View as JSON" }));
    expect(screen.getByText(/"action_id": "id00000001"/)).toBeInTheDocument();
    await userEvent.click(screen.getByRole("button", { name: "Hide JSON" }));
    expect(screen.queryByText(/"action_id"/)).not.toBeInTheDocument();
  });

  it("previews the escalation email", () => {
    const base = makeTicket();
    const ticket = makeTicket({ draft: { ...base.draft, action_type: "escalate_ticket", email: { to: "it-support@example.com", subject: "[NORMAL] IT: VPN", body: "Escalated by key:alice" }, order: null, policy_note: null } });
    render(<ApprovalCard ticket={ticket} canApprove onDecide={() => {}} />);
    expect(screen.getByText("Email to it-support@example.com")).toBeInTheDocument();
  });
});
