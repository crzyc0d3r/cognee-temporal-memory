"""Look inside the knowledge graph Cognee built from the scenario.

After ``memory_demo.py`` has run, this dumps the nodes and edges whose names
or properties match a pattern (default: the food-preference story), so you can
see how "loves steak", "cutting down on red meat" and "vegetarian" ended up as
separate, dated facts connected to the same person instead of one blurred
embedding -- and, when present, the time attributes the graph builder attached
to them.

    python inspect_graph.py                      # steak / vegetarian / peanut / Alex ...
    python inspect_graph.py --grep "sushi|sam"   # any regex
    python inspect_graph.py --all                # everything (can be long)
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
from typing import Any, Dict, Iterable, List, Tuple

DEFAULT_PATTERN = r"steak|ribeye|vegetarian|meat|peanut|allerg|prime|ember|doctor|cholesterol|alex"
TIME_KEYS = ("valid_from", "valid_to", "created_at", "updated_at", "time_from", "time_to", "timestamp",
             "start", "end", "date", "event_time")


def _label(props: Dict[str, Any]) -> str:
    for key in ("name", "text", "title", "description", "type"):
        val = props.get(key)
        if isinstance(val, str) and val.strip():
            return " ".join(val.split())[:120]
    return json.dumps({k: v for k, v in props.items() if isinstance(v, (str, int, float))})[:120]


def _times(props: Dict[str, Any]) -> str:
    found = {k: props[k] for k in TIME_KEYS if props.get(k)}
    return f"  [{', '.join(f'{k}={v}' for k, v in found.items())}]" if found else ""


def _matches(pattern: re.Pattern, *parts: Any) -> bool:
    blob = " ".join(json.dumps(p, default=str) if not isinstance(p, str) else p for p in parts)
    return bool(pattern.search(blob))


def print_graph(nodes: Iterable[Tuple[str, Dict[str, Any]]], edges: Iterable[Tuple[str, str, str, Dict[str, Any]]],
                pattern: re.Pattern, show_all: bool) -> None:
    nodes = list(nodes)
    edges = list(edges)
    by_id = {nid: props for nid, props in nodes}
    kept_nodes = [(nid, p) for nid, p in nodes if show_all or _matches(pattern, _label(p), p.get("type", ""))]
    kept_ids = {nid for nid, _ in kept_nodes}
    print(f"graph: {len(nodes)} nodes, {len(edges)} edges; showing {len(kept_nodes)} matching nodes\n")

    print("NODES")
    for nid, props in sorted(kept_nodes, key=lambda x: (str(x[1].get('type', '')), _label(x[1]))):
        print(f"  ({props.get('type', 'node')}) {_label(props)}{_times(props)}")

    print("\nEDGES (touching a shown node)")
    shown = 0
    for src, dst, rel, props in edges:
        if not show_all and src not in kept_ids and dst not in kept_ids:
            continue
        s = _label(by_id.get(src, {"name": src}))
        d = _label(by_id.get(dst, {"name": dst}))
        print(f"  {s}  --{rel}-->  {d}{_times(props or {})}")
        shown += 1
    print(f"\n{shown} edges shown")


async def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--grep", default=DEFAULT_PATTERN, help="case-insensitive regex over node labels/types")
    p.add_argument("--all", action="store_true", help="show every node and edge")
    args = p.parse_args()

    try:
        from dotenv import load_dotenv

        load_dotenv()
    except ImportError:
        pass

    from cognee.infrastructure.databases.graph import get_graph_engine

    graph = await get_graph_engine()
    nodes, edges = await graph.get_graph_data()
    print_graph(nodes, edges, re.compile(args.grep, re.IGNORECASE), args.all)


if __name__ == "__main__":
    asyncio.run(main())
