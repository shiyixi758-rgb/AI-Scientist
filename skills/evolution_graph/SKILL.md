---
name: evolution_graph
description: Build and visualize a research paper evolution graph showing citation/influence relationships between papers.
---

# Skill: Research Evolution Graph

Use `build_graph_from_knowledge` to build citation graphs that show
how research ideas evolved over time.

## When to use

- User asks: "show how these papers are related", "build a citation graph for X"
- User wants to understand a research lineage or identify seminal works
- User wants to visualize the influence structure of a field

## Tool name

`build_graph_from_knowledge`, `query_graph`, and `list_graphs`

---

## PREFERRED: build_from_knowledge (always works, no rate limits)

Use this when you know (or can infer from your training knowledge) the key papers
and their relationships. This uses arXiv for metadata and requires NO external
citation API — so it **never hits rate limits**.

```
build_graph_from_knowledge(
    graph_name="video-gen-2025",
    paper_ids=[
        "1503.03585",   # NCSN (score-based)
        "2006.11239",   # DDPM
        "2112.10752",   # LDM (Stable Diffusion)
        "2212.09748",   # DiT
        "2403.03206",   # SD3 / Rectified Flow
        "2412.03603",   # HunyuanVideo
        "2503.20314",   # Wan2.1
    ],
    edges=[
        ["2006.11239", "1503.03585"],   # DDPM builds on NCSN
        ["2112.10752", "2006.11239"],   # LDM builds on DDPM
        ["2212.09748", "2112.10752"],   # DiT builds on LDM
        ["2403.03206", "2212.09748"],   # SD3 builds on DiT
        ["2403.03206", "2112.10752"],   # SD3 also on LDM
        ["2412.03603", "2212.09748"],   # HunyuanVideo on DiT
        ["2412.03603", "2403.03206"],   # HunyuanVideo on SD3
        ["2503.20314", "2412.03603"],   # Wan2.1 on HunyuanVideo
        ["2503.20314", "2212.09748"],   # Wan2.1 on DiT
    ]
)
```

**Edge direction**: `[from_id, to_id]` means `from` CITES or BUILDS ON `to`
(from = newer paper, to = older/foundational paper).

**How to determine edges**: Use your training knowledge of the field.
Check each paper's abstract/introduction for "based on", "following", "building on",
or explicit citations to identify which papers directly influenced others.

---

## Explore and query the graph

After building, run queries on the saved graph:

```
# Graph statistics
query_graph(graph_name="video-gen-2025", query_type="summary")

# Most influential papers (PageRank)
query_graph(graph_name="video-gen-2025", query_type="influential")

# What does HunyuanVideo build on?
query_graph(graph_name="video-gen-2025",
    query_type="ancestors", source_id="arxiv:2412.03603")

# Citation path between two papers
query_graph(graph_name="video-gen-2025",
    query_type="path", source_id="arxiv:2503.20314", target_id="arxiv:1503.03585")
```

## Add more papers

```
build_graph_from_knowledge(
    graph_name="video-gen-2025",
    paper_ids=["2302.05543"],   # new paper to add
    edges=[["2412.03603", "2302.05543"]]
)
```

## List saved graphs

```
list_graphs()
```

---

## After building

1. Report stats: number of papers (nodes), edges, year range.
2. Tell the user to open the HTML path returned by `build_graph_from_knowledge`.
3. Show top influential papers from `query_type="influential"`.
4. Offer to find citation paths between specific papers.

## Error handling

- "Paper not found" → wrong arXiv ID, search with `web_search` first.
- arXiv fetch failed → graph is still built, but nodes show IDs instead of titles.
