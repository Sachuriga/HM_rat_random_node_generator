"""Load the bundled HexMaze layout or a temporary CSV override."""

import csv
import io
import math
from pathlib import Path

import networkx as nx

from protocol_utils import MAZE_REMOVED_NODES, build_maze_graph

DEFAULT_LAYOUT = Path(__file__).resolve().with_name("node_list_new.csv")


def parse_layout(data: bytes) -> nx.Graph:
    rows = []
    seen = set()
    reader = csv.reader(io.StringIO(data.decode("utf-8-sig")), strict=True)
    for row in reader:
        if not row:
            continue
        try:
            raw_id, raw_x, raw_y = row
            node, x, y = int(raw_id), float(raw_x), float(raw_y)
            if not (math.isfinite(x) and math.isfinite(y)):
                raise ValueError
        except ValueError as exc:
            raise ValueError(f"Line {reader.line_num} needs a numeric node ID and two finite coordinates.") from exc
        if node in seen:
            raise ValueError(f"Duplicate node ID {node} on line {reader.line_num}.")
        if node // 100 not in (1, 2, 3, 4) and str(node) not in MAZE_REMOVED_NODES:
            raise ValueError(f"Unknown island for node {node}.")
        seen.add(node)
        rows.append((node, x, y))

    graph, missing = build_maze_graph(rows)
    if missing:
        raise ValueError("Missing bridge endpoints for " + ", ".join(f"{u}-{v}" for u, v in missing))
    if not nx.is_connected(graph):
        raise ValueError("The maze contains unreachable nodes. Check the coordinates.")
    return graph
