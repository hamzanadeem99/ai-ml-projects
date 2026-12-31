"""Command line interface.

rag ingest      build or update the index from the docs directory
rag ask "..."   answer one question
rag chat        interactive conversation with follow-up questions
rag serve       start the HTTP API
rag eval        run the golden set (retrieval metrics + Ragas) and apply release thresholds
rag calibrate   suggest the "I don't know" threshold from the golden set
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from .config import ConfigError, Settings
from .llm import LLMUnavailable
from .logging_setup import configure_logging
from .schemas import Answer, Turn


def _print_answer(answer: Answer, debug: bool = False) -> None:
    print(answer.answer)
    if answer.citations:
        print("\nSources:")
        for c in answer.citations:
            where = c.title + (f" > {c.section}" if c.section else "") + (f" (p. {c.page})" if c.page else "")
            print(f"  [{c.id}] {where}  ({c.doc_id})")
    elif not answer.answered:
        print(f"\n(no answer given: {answer.abstain_reason})")
    if debug:
        print("\n--- debug ---")
        print(json.dumps(answer.debug, indent=2, default=str))


def cmd_ingest(args: argparse.Namespace, settings: Settings) -> int:
    from .chunking import chunk_corpus
    from .embeddings import build_embedder
    from .index import HybridIndex
    from .loaders import load_documents

    docs_dir = Path(args.docs) if args.docs else settings.docs_dir
    index_dir = Path(args.index) if args.index else settings.index_dir
    started = time.perf_counter()

    docs = load_documents(docs_dir)
    chunks = chunk_corpus(docs, settings.chunk_words, settings.chunk_overlap_words)
    embedder = build_embedder(settings)

    previous = None
    if not args.full and HybridIndex.exists(index_dir):
        try:
            previous = HybridIndex.load(index_dir)
        except Exception as exc:  # a damaged old index only costs us the embedding cache
            print(f"warning: ignoring unreadable previous index ({exc})", file=sys.stderr)

    index, stats = HybridIndex.build(chunks, embedder, previous)
    index.save(index_dir)
    restricted = sum(1 for d in docs if d.acl != ("all",))
    print(
        f"Indexed {len(docs)} documents ({restricted} with restricted access) into {stats.total} chunks: "
        f"{stats.embedded} embedded, {stats.reused} reused. "
        f"{time.perf_counter() - started:.1f}s -> {index_dir}"
    )
    return 0


def cmd_ask(args: argparse.Namespace, settings: Settings) -> int:
    from .bootstrap import load_pipeline

    answer = load_pipeline(settings).ask(args.question, groups=args.group or ["all"])
    _print_answer(answer, args.debug)
    return 0


def cmd_chat(args: argparse.Namespace, settings: Settings) -> int:
    from .bootstrap import load_pipeline

    pipeline = load_pipeline(settings)
    groups = args.group or ["all"]
    history: list[Turn] = []
    print("Enterprise RAG chat. /reset clears the conversation, /quit exits.")
    while True:
        try:
            question = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if not question:
            continue
        if question in {"/quit", "/exit"}:
            return 0
        if question == "/reset":
            history.clear()
            print("(conversation cleared)")
            continue
        answer = pipeline.ask(question, history, groups=groups)
        print("\nAssistant: ", end="")
        _print_answer(answer, args.debug)
        history += [Turn("user", question), Turn("assistant", answer.answer)]


def cmd_serve(args: argparse.Namespace, settings: Settings) -> int:
    import uvicorn

    configure_logging(settings.log_level, json_logs=True)
    uvicorn.run(
        "enterprise_rag.api:create_app",
        factory=True,
        host=args.host,
        port=args.port,
        log_config=None,
        proxy_headers=settings.trust_proxy_headers,
        forwarded_allow_ips="*" if settings.trust_proxy_headers else None,
    )
    return 0


def cmd_eval(args: argparse.Namespace, settings: Settings) -> int:
    from .evaluation.runner import format_report, run_evaluation, save_report

    report = run_evaluation(
        settings,
        Path(args.golden) if args.golden else None,
        retrieval_only=args.retrieval_only,
        with_ragas=not args.no_ragas,
        limit=args.limit,
    )
    print(format_report(report))
    path = save_report(report, settings.reports_dir)
    print(f"\nFull report: {path}")
    return 1 if (args.gate and report.failures) else 0


def cmd_calibrate(args: argparse.Namespace, settings: Settings) -> int:
    from .evaluation.calibrate import run_calibration

    print(run_calibration(settings, Path(args.golden) if args.golden else None))
    return 0


def cmd_eval_router(args: argparse.Namespace, settings: Settings) -> int:
    from .evaluation.router_eval import evaluate, load_cases
    from .llm import build_llm

    cases = load_cases(Path(args.dataset))
    llm = build_llm(settings, model=settings.router_model) if settings.router_model else build_llm(settings)
    report = evaluate(cases, llm)
    print(
        f"cases: {report['cases']}   route accuracy: {report['route_accuracy']:.2f}   "
        f"action accuracy: {report['action_accuracy']:.2f}"
    )
    for route, row in report["per_route"].items():
        print(f"  {route:<26} {row['correct']}/{row['cases']}")
    for mistake in report["mistakes"]:
        print(f"  MISS {mistake['id']}: {mistake['message']!r} expected {mistake['expected']} got {mistake['got']}")
    if args.gate and report["route_accuracy"] < args.min_accuracy:
        print(f"route accuracy {report['route_accuracy']:.2f} is below the required {args.min_accuracy:.2f}")
        return 1
    return 0


def cmd_mock_support(args: argparse.Namespace, settings: Settings) -> int:
    import uvicorn

    from .agent.demo_backend import create_support_app

    key = settings.support_api_key.get_secret_value() if settings.support_api_key else None
    uvicorn.run(create_support_app(api_key=key), host=args.host, port=args.port, log_level="warning")
    return 0


def cmd_export_openapi(args: argparse.Namespace, settings: Settings) -> int:
    import json

    from .api import create_app

    # model_construct() uses the built-in defaults and ignores the environment, so the schema is reproducible.
    schema = create_app(settings=Settings.model_construct()).openapi()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(schema, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"OpenAPI schema written to {out}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="rag", description="Enterprise RAG toolkit")
    parser.add_argument("-v", "--verbose", action="store_true", help="show INFO logs (put before the command)")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("ingest", help="build or update the index")
    p.add_argument("--docs", help="documents directory (default: DOCS_DIR)")
    p.add_argument("--index", help="index directory (default: INDEX_DIR)")
    p.add_argument("--full", action="store_true", help="ignore the previous index and re-embed everything")
    p.set_defaults(func=cmd_ingest)

    for name, func, help_text in (("ask", cmd_ask, "answer one question"), ("chat", cmd_chat, "interactive chat")):
        p = sub.add_parser(name, help=help_text)
        if name == "ask":
            p.add_argument("question")
        p.add_argument("--group", action="append", help="access group of the asker (repeatable; default: all)")
        p.add_argument("--debug", action="store_true", help="print retrieval scores and timings")
        p.set_defaults(func=func)

    p = sub.add_parser("serve", help="start the HTTP API")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.set_defaults(func=cmd_serve)

    p = sub.add_parser("eval", help="evaluate on the golden set")
    p.add_argument("--golden", help="golden set path (default: GOLDEN_PATH)")
    p.add_argument("--retrieval-only", action="store_true", help="no LLM calls; measure retrieval and the gate")
    p.add_argument("--no-ragas", action="store_true", help="skip the LLM-judged Ragas metrics")
    p.add_argument("--limit", type=int, help="only the first N questions (quick check)")
    p.add_argument("--gate", action="store_true", help="exit with status 1 if any release threshold fails")
    p.set_defaults(func=cmd_eval)

    p = sub.add_parser("calibrate", help="suggest the abstain threshold")
    p.add_argument("--golden", help="golden set path (default: GOLDEN_PATH)")
    p.set_defaults(func=cmd_calibrate)
    p = sub.add_parser("eval-router", help="measure the triage step on a labelled set (calls the model)")
    p.add_argument("--dataset", default="data/eval/router_set.jsonl")
    p.add_argument("--gate", action="store_true", help="exit with an error when route accuracy is too low")
    p.add_argument("--min-accuracy", type=float, default=0.9)
    p.set_defaults(func=cmd_eval_router)

    p = sub.add_parser("mock-support", help="run the demo support REST backend")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=9000)
    p.set_defaults(func=cmd_mock_support)

    p = sub.add_parser("export-openapi", help="write the OpenAPI schema for the frontend")
    p.add_argument("--out", default="frontend/openapi/openapi.json")
    p.set_defaults(func=cmd_export_openapi)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    settings = Settings()
    configure_logging("INFO" if args.verbose else "WARNING", json_logs=False)  # `serve` switches to JSON logs
    try:
        return args.func(args, settings)
    except (ConfigError, FileNotFoundError, LLMUnavailable, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
