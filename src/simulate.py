# This script runs the baseline localization policy π₀ over a range of belief-set sizes
# and records the number of moves needed to localize for each trial.

import csv
import random
import networkx as nx                 
from pathlib import Path

import numpy as np
from src.map import GridMap          
from src.policy0 import Policy0       


def run_simulation(
    grid_path: str,
    target: tuple[int,int],
    sizes: list[int],
    trials_per_size: int,
    out_csv: str
):
    # Runs the baseline policy on a map over multiple belief-set sizes.
    
    # 1) Load the map into a GridMap object
    if grid_path.endswith(".npy"):
        gm = GridMap.from_npy(grid_path)
    else:
        gm = GridMap.from_txt(grid_path)

    # 2) Instantiate the baseline policy with the map and target cell
    policy = Policy0(gm, target)

    # 3) Determine which free cells can actually reach the target
    free_cells = list(nx.node_connected_component(gm.graph, target))
    print(f"Total reachable cells: {len(free_cells)}")

    # Prepare CSV output
    out_path = Path(out_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Open CSV for writing
    with open(out_csv, "w", newline="") as f:
        writer = csv.writer(f)
        # Write header row
        writer.writerow(["initial_size", "moves"]);

        # Loop over each belief-set size k
        for k in sizes:
            # Skip invalid sizes
            if k < 1 or k > len(free_cells):
                print(f"  • skip size {k}: invalid (must be 1–{len(free_cells)})")
                continue

            print(f"Running size = {k} ({trials_per_size} trials)…")

            # For each trial, sample an initial belief and true start, then localize
            for t in range(trials_per_size):
                # Sample k distinct free cells as initial belief set
                init_set = set(random.sample(free_cells, k))
                # Pick one of them to be the true starting location
                true_start = random.choice(list(init_set))

                try:
                    # Run π₀ and get number of moves to localize
                    moves = policy.localize(true_start, initial_positions=init_set)
                except nx.NetworkXNoPath:
                    # In the unlikely event a path is not found, skip this trial
                    print(f"    Trial {t+1}: skip, no path for true_start={true_start}")
                    continue

                # Record the result
                writer.writerow([k, moves])

    print(f"\nSimulation complete. Results saved to {out_csv}")


if __name__ == "__main__":
    MAP_FILE        = "maps/ship_deck.txt"       
    TARGET_CELL     = (3, 1)                      # First empty cell
    TRIALS_PER_SIZE = 50                          # trials for each size
    OUTPUT_CSV      = "data/trials.csv"         

    # Load map once to compute dynamic sizes
    if MAP_FILE.endswith(".npy"):
        gm = GridMap.from_npy(MAP_FILE)
    else:
        gm = GridMap.from_txt(MAP_FILE)

    # Compute all reachable free cells from the target
    reachable = list(nx.node_connected_component(gm.graph, TARGET_CELL))
    # Create sizes list from 1 up to total reachable cells
    SIZES = list(range(1, len(reachable) + 1))

    # Run the simulation over all sizes
    run_simulation(
        grid_path       = MAP_FILE,
        target          = TARGET_CELL,
        sizes           = SIZES,
        trials_per_size = TRIALS_PER_SIZE,
        out_csv         = OUTPUT_CSV
    )
