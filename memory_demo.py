"""Build agent memory over the three-week scenario with Cognee and compare
similarity-only retrieval against graph + temporal retrieval.

The whole memory layer is four calls:

    cognee.add(...)      ingest the dated conversations into a dataset
    cognee.cognify(...)  extract entities / relationships / events into a knowledge graph
                         (temporal_cognify=True also builds the event timeline)
    cognee.memify(...)   enrichment pass over the graph (weights, derived structure)
    cognee.search(...)   retrieve -- with a query_type that decides HOW

Then every query is answered three ways:

    SearchType.CHUNKS            pure vector similarity over raw chunks (the "vector DB only" baseline)
    SearchType.GRAPH_COMPLETION  graph-aware retrieval + LLM answer
    SearchType.TEMPORAL          time-aware retrieval over the extracted event timeline + LLM answer

and checked against what a correct, memory-aware answer must (not) mention.

Usage::

    cp .env.example .env               # LLM_API_KEY=...  (OpenAI by default; see README for other providers)
    python memory_demo.py              # prune, ingest, cognify, memify, query
    python memory_demo.py --no-reset   # reuse an existing graph, just query
    python memory_demo.py --dry-run    # print the documents and the plan without touching Cognee
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time
from typing import Any, List

from scenario import DATASET, QUERIES, SESSIONS, USER, Query, check_answer, documents, timeline


# ---------------------------------------------------------------------------
# Rendering helpers (no Cognee imports here so --dry-run works anywhere)
# ---------------------------------------------------------------------------
def render_result(result: Any, limit: int = 3) -> str:
    """Cognee returns lists of strings (completions) or lists of dicts (chunks); flatten for display."""
    if result is None:
        return "(no result)"
    if isinstance(result, str):
        return result.strip()
    if isinstance(result, dict):
        text = result.get("text") or result.get("content") or result.get("answer")
        return str(text).strip() if text else json.dumps(result)[:300]
    if isinstance(result, (list, tuple)):
        parts = [render_result(r, limit) for r in list(result)[:limit]]
        return "\n      ".join(p.replace("\n", " ")[:300] for p in parts if p)
    return str(result)


def banner(text: str) -> None:
    print("\n" + "=" * 88 + f"\n{text}\n" + "=" * 88)


def print_plan() -> None:
    banner("Scenario timeline")
    for d, summary in timeline():
        print(f"  {d}  {summary}")
    banner("Documents that will be ingested (one per conversation)")
    for doc in documents():
        print(doc)
        print("-" * 88)
    banner("Pipeline")
    print(f"""  1. cognee.prune.prune_data() / prune_system(metadata=True)      -- start from an empty memory
  2. cognee.add(<{len(SESSIONS)} documents>, dataset_name={DATASET!r})            -- ingest
  3. cognee.cognify(datasets=[{DATASET!r}], temporal_cognify=True)  -- entities, relations, event timeline
  4. cognee.memify(dataset={DATASET!r})                              -- enrichment pass over the graph
  5. for each query: search with CHUNKS (similarity baseline), GRAPH_COMPLETION, TEMPORAL""")
    banner("Queries and what a memory-aware answer must satisfy")
    for q in QUERIES:
        print(f"  [{q.asked_on}] {q.text}")
        print(f"      expect any of : {list(q.expect_any)}")
        if q.reject_any:
            print(f"      reject any of : {list(q.reject_any)}")
        print(f"      why           : {q.why}")


# ---------------------------------------------------------------------------
# The Cognee pipeline
# ---------------------------------------------------------------------------
async def build_memory(reset: bool, run_memify: bool) -> None:
    import cognee

    if reset:
        print("pruning previous data and system state ...")
        await cognee.prune.prune_data()
        await cognee.prune.prune_system(metadata=True)

    t0 = time.time()
    print(f"adding {len(SESSIONS)} conversations to dataset {DATASET!r} ...")
    await cognee.add(documents(), dataset_name=DATASET)

    print("cognify: extracting entities, relationships and the event timeline ...")
    await cognee.cognify(datasets=[DATASET], temporal_cognify=True)

    if run_memify:
        print("memify: enriching the graph ...")
        await cognee.memify(dataset=DATASET)
    print(f"memory built in {time.time() - t0:.1f}s")


async def ask(query: Query, modes: List[str], top_k: int) -> dict:
    import cognee
    from cognee import SearchType

    results = {}
    for mode in modes:
        search_type = getattr(SearchType, mode)
        try:
            out = await cognee.search(
                query_text=f"(Asked on {query.asked_on}.) {query.text}",
                query_type=search_type,
                datasets=[DATASET],
                top_k=top_k,
            )
        except Exception as exc:  # keep going so the other modes still print
            out = f"ERROR: {type(exc).__name__}: {exc}"
        results[mode] = out
    return results


async def run(args: argparse.Namespace) -> int:
    if not os.environ.get("LLM_API_KEY"):
        print("LLM_API_KEY is not set. Copy .env.example to .env and add a key (or run with --dry-run).", file=sys.stderr)
        return 2

    if not args.query_only:
        await build_memory(reset=not args.no_reset, run_memify=not args.no_memify)

    modes = ["CHUNKS", "GRAPH_COMPLETION", "TEMPORAL"] if not args.modes else args.modes
    scorecard = []
    for q in QUERIES:
        banner(f"[{q.asked_on}] {q.text}")
        print(f"why it matters: {q.why}")
        res = await ask(q, modes, args.top_k)
        for mode in modes:
            label = {"CHUNKS": "similarity only (CHUNKS)", "GRAPH_COMPLETION": "graph (GRAPH_COMPLETION)",
                     "TEMPORAL": "graph + time (TEMPORAL)"}.get(mode, mode)
            rendered = render_result(res[mode], limit=args.top_k)
            print(f"\n  {label}:\n      {rendered}")
            if mode != "CHUNKS":  # chunks are raw context, not an answer -- only completions are judged
                ok, reason = check_answer(rendered, q)
                scorecard.append((q.text, mode, ok, reason))
                print(f"      -> {'PASS' if ok else 'FAIL'}: {reason}")

    banner("Scorecard")
    for text, mode, ok, reason in scorecard:
        print(f"  {'PASS' if ok else 'FAIL':4s} {mode:17s} {text[:60]:60s} {reason}")
    failures = sum(1 for *_, ok, _r in scorecard if not ok)
    print(f"\n{len(scorecard) - failures}/{len(scorecard)} memory-aware answers passed.")
    return 0 if failures == 0 else 1


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dry-run", action="store_true", help="print documents, plan and queries; do not import or call Cognee")
    p.add_argument("--no-reset", action="store_true", help="do not prune existing Cognee data before ingesting")
    p.add_argument("--no-memify", action="store_true", help="skip the memify enrichment pass")
    p.add_argument("--query-only", action="store_true", help="skip ingestion entirely and just run the queries")
    p.add_argument("--modes", nargs="*", choices=["CHUNKS", "GRAPH_COMPLETION", "TEMPORAL", "RAG_COMPLETION",
                                                    "GRAPH_COMPLETION_COT", "SUMMARIES"],
                   help="search types to run (default: CHUNKS GRAPH_COMPLETION TEMPORAL)")
    p.add_argument("--top-k", type=int, default=5)
    args = p.parse_args()

    if args.dry_run:
        print_plan()
        return

    try:
        from dotenv import load_dotenv

        load_dotenv()
    except ImportError:
        pass
    sys.exit(asyncio.run(run(args)))


if __name__ == "__main__":
    main()
