"""Assembles the LangGraph workflow from the nodes."""

from __future__ import annotations

from typing import Any

from langgraph.graph import END, START, StateGraph

from . import nodes
from .nodes import AgentDeps, AgentState


def build_graph(deps: AgentDeps, checkpointer: Any):
    """Compile the support workflow. The checkpointer holds each thread's state, which is the agent's
    memory and also what lets a run pause at an interrupt and continue later, even after a restart."""
    graph = StateGraph(AgentState)
    graph.add_node("router", nodes.make_router(deps))
    graph.add_node("rag", nodes.make_rag(deps))
    graph.add_node("action_collect", nodes.make_collect(deps))
    graph.add_node("action_ask", nodes.make_ask(deps))
    graph.add_node("action_give_up", nodes.make_give_up(deps))
    graph.add_node("action_lookup", nodes.make_lookup(deps))
    graph.add_node("action_draft", nodes.make_draft(deps))
    graph.add_node("action_approval", nodes.make_approval(deps))
    graph.add_node("action_execute", nodes.make_execute(deps))
    graph.add_node("action_cancel", nodes.make_cancel(deps))
    graph.add_node("fallback", nodes.make_fallback(deps))

    graph.add_edge(START, "router")
    graph.add_conditional_edges(
        "router",
        nodes.route_after_router,
        {"rag": "rag", "action_collect": "action_collect", "fallback": "fallback"},
    )
    graph.add_conditional_edges("rag", nodes.route_after_rag, {"__end__": END, "action_draft": "action_draft"})
    graph.add_conditional_edges(
        "action_collect",
        nodes.route_after_collect(deps.settings),
        {
            "action_ask": "action_ask",
            "action_give_up": "action_give_up",
            "action_lookup": "action_lookup",
            "action_draft": "action_draft",
        },
    )
    graph.add_edge("action_ask", "action_collect")
    graph.add_conditional_edges(
        "action_draft", nodes.route_after_draft, {"action_approval": "action_approval", "__end__": END}
    )
    graph.add_conditional_edges(
        "action_approval",
        nodes.route_after_approval,
        {"action_execute": "action_execute", "action_cancel": "action_cancel"},
    )
    for terminal in ("action_give_up", "action_lookup", "action_execute", "action_cancel", "fallback"):
        graph.add_edge(terminal, END)
    return graph.compile(checkpointer=checkpointer)
