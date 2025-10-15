# src/compare.py

import csv
import random
import networkx as nx
from pathlib import Path

import numpy as np
from src.map     import GridMap
from src.policy0 import Policy0
from src.policy import Policy

def compare(
    map_file: str,
    sizes: list[int],
    trials: int,
    out_csv: str
):
    # 1) Load the map
    gm = GridMap.from_txt(map_file) if map_file.endswith(".txt") else GridMap.from_npy(map_file)

    # 2) Pick a free-cell target (first node in the graph)
    all_free = list(gm.graph.nodes())
    if not all_free:
        raise RuntimeError("Map has no free cells!")
    target = all_free[0]
    print(f"Using target cell {target}. Total free cells: {len(all_free)}")

    # 3) Compute the connected component of that target
    reachable = nx.node_connected_component(gm.graph, target)
    free_cells = list(reachable)
    print(f"→ {len(free_cells)} cells can reach {target}")

    # 4) Instantiate both policies
    p0 = Policy0(gm, target)
    p1 = Policy(gm, "data/models/estimator.pkl")

    # 5) Prepare output CSV
    out_path = Path(out_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", newline="") as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(["initial_size", "moves0", "moves1"])

        # 6) For each initial-set size
        for k in sizes:
            if k < 1 or k > len(free_cells):
                print(f"Skipping size={k}: must be between 1 and {len(free_cells)}")
                continue

            print(f"\n=== size={k} ({trials} trials) ===")
            for t in range(1, trials + 1):
                # sample initial belief from reachable cells only
                init_set = set(random.sample(free_cells, k))
                true_start = random.choice(tuple(init_set))

                # run baseline and lookahead
                m0 = p0.localize(true_start, initial_positions=init_set)
                m1 = p1.localize(true_start, initial_positions=init_set)

                writer.writerow([k, m0, m1])

            print(f"✔ Done size={k}")

    print(f"\nComparison complete. Results saved to {out_csv}")


if __name__ == "__main__":
    compare(
        map_file = "maps/ship_deck.txt",  # map
        sizes    = [2, 4, 8, 16, 32, 64],
        trials   = 50,
        out_csv  = "data/compare.csv"
    )
