# cognee-temporal-memory

Why similarity isn't memory — demonstrated with [Cognee](https://github.com/topoteretes/cognee),
an open-source memory engine that combines a vector store, a knowledge graph
and a relational store behind four calls: `add()`, `cognify()`, `memify()`,
`search()`.

A user talks to an assistant over three weeks. Week 1: *"I love steak, Prime &
Ember is my Friday steakhouse."* Week 2: *"My doctor says cut down on red
meat."* Week 3: *"As of today I'm fully vegetarian."* Then:

> Recommend a restaurant for dinner tonight.

A vector database answers with the most *similar* stored text — three weeks of
steak enthusiasm — and recommends the steakhouse. Memory has to do three
things similarity cannot: know which fact is **current** (vegetarian), treat
the older facts as **superseded** rather than equally valid, and still **keep
them as history** ("what did Alex like in early March?" → steak). This project
builds that memory with Cognee and checks all three behaviours, side by side
with the similarity-only baseline produced by the very same store.

## What it does

`memory_demo.py` runs the full memory layer:

1. `cognee.prune.*` — start from an empty memory (optional).
2. `cognee.add(documents, dataset_name=...)` — ingest the three dated
   conversations. Each document states its date in the text, so the graph
   builder can anchor facts in time instead of using the ingestion timestamp.
3. `cognee.cognify(datasets=[...], temporal_cognify=True)` — an LLM extracts
   entities (*Alex, steak, Prime & Ember, peanuts, the doctor*), relationships
   and **dated events** into a knowledge graph; chunks and nodes are embedded
   into the vector store; provenance lives in the relational store.
4. `cognee.memify(dataset=...)` — the enrichment pass over the finished graph
   (derived structure, weights).
5. `cognee.search(...)` for every query with three `SearchType`s:

| `SearchType` | What it is | What it does on the dinner query |
| --- | --- | --- |
| `CHUNKS` | raw vector similarity over text chunks — the "vector DB only" baseline | returns the steak chunks: closest in meaning, wrong in time |
| `GRAPH_COMPLETION` | graph-aware retrieval (entities + relationships) → LLM answer | sees *Alex → is → vegetarian* alongside the older preference and reasons about them |
| `TEMPORAL` | retrieval over the extracted **event timeline** → LLM answer | orders the events: loved steak (03-04) → doctor's advice (03-12) → vegetarian (03-20) |

Every completion is checked against the scenario's expectations — the dinner
recommendation must be vegetarian/plant-based and must *not* be the steakhouse;
the history question must still surface steak; the "when" question must return
2024-03-20; the allergy question (a control that similarity handles fine) must
return peanuts — and a scorecard is printed.

`inspect_graph.py` dumps the nodes and edges Cognee actually built for the
story, including any time attributes on them, so you can see the three
preference facts sitting as distinct dated nodes on the same person rather
than blurring into one embedding.

## Code map

| File | Responsibility |
| --- | --- |
| `scenario.py` | The data: three dated `Session`s rendered as documents, four `Query`s with expected/rejected terms and the reason each one matters, `check_answer()` for scoring free-text answers. |
| `memory_demo.py` | The Cognee pipeline (`add → cognify → memify → search`) and the three-way comparison with a PASS/FAIL scorecard. `--dry-run` prints documents, plan and queries without importing Cognee. |
| `inspect_graph.py` | Reads the graph back through Cognee's graph engine and prints matching nodes/edges with their time attributes. Pure printing logic is separate so it is unit-tested. |
| `tests/test_scenario.py` | Scenario integrity, answer checking, result rendering, graph printing, and the dry run — all offline. |
| `.env.example` | `LLM_API_KEY` (OpenAI by default) and the overrides for a local Ollama setup. |

## Architecture

```mermaid
flowchart LR
    subgraph IN[Dated conversations]
        S1["2024-03-04<br/>loves steak - Prime and Ember<br/>peanut allergy"]
        S2["2024-03-12<br/>doctor: cut red meat"]
        S3["2024-03-20<br/>fully vegetarian"]
    end
    S1 & S2 & S3 --> ADD["cognee.add"]
    ADD --> COG["cognee.cognify<br/>temporal_cognify=True"]
    COG --> VEC[("vector store<br/>chunk + node embeddings")]
    COG --> GRAPH[("knowledge graph<br/>Alex -loves-> steak - 03-04<br/>Alex -is-> vegetarian - 03-20")]
    COG --> REL[("relational store<br/>documents - provenance")]
    GRAPH --> MEM["cognee.memify<br/>enrichment"]
    Q["query: dinner tonight?<br/>asked 2024-03-22"] --> CH["search CHUNKS<br/>similarity only"]
    Q --> GC["search GRAPH_COMPLETION"]
    Q --> TP["search TEMPORAL"]
    VEC --> CH
    VEC & GRAPH --> GC
    GRAPH --> TP
    CH -->|"steakhouse chunks"| OUT1["wrong: past preference"]
    GC & TP -->|"vegetarian recommendation<br/>history retained"| OUT2["right: current state"]
```

## Run it

```bash
pip install -r requirements.txt          # cognee bundles LanceDB (vector), Kuzu (graph) and SQLite (relational)
cp .env.example .env                     # set LLM_API_KEY (OpenAI) — or the Ollama block for a fully local run

python memory_demo.py --dry-run          # no key needed: documents, plan, queries
python memory_demo.py                    # prune → add → cognify → memify → query, prints the scorecard
python memory_demo.py --query-only       # re-run the queries against the existing memory
python memory_demo.py --modes CHUNKS TEMPORAL --top-k 3
python inspect_graph.py                  # look at the nodes/edges behind the answers
pytest -q                                # offline tests
```

The first full run takes a minute or two: `cognify` makes several LLM calls
per document to extract the graph. Answers come from an LLM, so exact wording
varies between runs; the scorecard checks for the *behaviour* (vegetarian, not
steakhouse; steak still in history; the right date) rather than a fixed string.

## What to look for

- **CHUNKS vs. GRAPH_COMPLETION / TEMPORAL on the dinner query.** The chunk
  hits are the week-1 steak lines — perfectly similar, out of date. The
  graph-aware answers recommend something vegetarian and usually explain the
  change.
- **The history query still says steak.** Superseding a fact did not delete
  it. Deleting would be the naive "just overwrite the preference" fix, and it
  breaks any question about the past.
- **`inspect_graph.py`.** The same person node connects to *steak*, *red
  meat* and *vegetarian* through separate relationships, each traceable to a
  dated conversation — which is what makes "current vs. former" answerable at
  all.

## Notes

- The scenario is tiny on purpose; the same four calls scale to PDFs, audio and
  images as `add()` inputs and to many datasets.
- Cognee's newer shorthand `remember()` / `recall()` / `forget()` wraps the
  same pipeline (`remember` = `add` + `cognify` + optional improvement pass);
  the explicit four-call form is used here so each stage is visible.
- If a query type errors in your Cognee version (the enum grows over time),
  drop it with `--modes`.

## Upstream

- Cognee — https://github.com/topoteretes/cognee (docs: https://docs.cognee.ai)
