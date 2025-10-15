# src/policy1.py
# One-step lookahead localization policy π₁ using a learned cost-to-go model.
import joblib
import random
import pandas as pd
from src.map    import GridMap, DIRS
from src.belief import Belief

class Policy1:
    def __init__(self, grid_map: GridMap, model_path: str):
        """
        Initialize Policy1 with a map and a path to the trained regression model.
        """
        self.map   = grid_map
        # Load the RandomForest (or other) regressor
        self.model = joblib.load(model_path)
        # Determine the feature names expected by the model
        if hasattr(self.model, 'feature_names_in_'):
            self.features = list(self.model.feature_names_in_)
        else:
            # Fallback if the model wasn't trained with feature_names_in_
            self.features = ['initial_size']

    def localize(
        self,
        true_start: tuple[int,int],
        initial_positions: set[tuple[int,int]] = None,
        verbose: bool = False
    ) -> int:
        
       # Run one localization trial under Policy1.
       # Policy1 uses a one-step lookahead: at each belief state L, for each
       # move direction d, it computes the next belief sets L+ (success) and L-
       # (bump), predicts their costs via the regressor, and picks d minimizing
       # expected cost.

        
        # Initialize belief state
        belief   = Belief(self.map, initial_positions)
        # Simulated true position for bump/success
        true_pos = true_start
        moves    = 0
        # Keep the initial belief size for safety break
        L0_size  = belief.size()

        # Continue until belief collapses to a single position
        while not belief.is_localized():
            L = belief.positions()  # current set of hypotheses
            if verbose:
                print(f"[iter {moves:03d}] |L| = {len(L)}")

            best_d, best_cost = None, float('inf')

            # Evaluate each cardinal direction
            for d, (dx, dy) in DIRS.items():
                L_plus, L_minus = set(), set()
                succ_count = 0
                # Partition current belief into successors for success/bump
                for (x, y) in L:
                    nx, ny = x + dx, y + dy
                    # Check if moving from (x,y) in direction d stays in free cell
                    in_bounds = (0 <= nx < self.map.height and 0 <= ny < self.map.width)
                    free_cell = in_bounds and self.map.grid[nx, ny] == 0
                    if free_cell:
                        L_plus.add((nx, ny))
                        succ_count += 1
                    else:
                        L_minus.add((x, y))

                # Skip any move that doesn't shrink the belief
                if len(L_plus) == len(L) or len(L_minus) == len(L):
                    if verbose:
                        print(f"  Skipping {d}: no shrink (|L+|={len(L_plus)},|L-|={len(L_minus)})")
                    continue

                # Probability of success under current belief
                p_succ = succ_count / len(L)
                # Build DataFrames for model prediction
                df_p = pd.DataFrame([[len(L_plus)]], columns=self.features)
                df_m = pd.DataFrame([[len(L_minus)]], columns=self.features)
                # Predict costs for success/bump beliefs
                cost_p = self.model.predict(df_p)[0]
                cost_m = self.model.predict(df_m)[0]
                # Expected cost of move d
                exp_cost = p_succ * cost_p + (1 - p_succ) * cost_m

                # Track best direction
                if exp_cost < best_cost:
                    best_cost, best_d = exp_cost, d

            # If no direction reduces belief, fallback to random
            if best_d is None:
                best_d = random.choice(list(DIRS.keys()))
                if verbose:
                    print(f"  Fallback random move -> {best_d}")
            elif verbose:
                print(f"  Chose {best_d} with est_cost={best_cost:.2f}")

            # Execute chosen move
            dx, dy = DIRS[best_d]
            nxt = (true_pos[0] + dx, true_pos[1] + dy)
            success = (
                0 <= nxt[0] < self.map.height and
                0 <= nxt[1] < self.map.width and
                self.map.grid[nxt] == 0
            )
            if verbose:
                print(f"    move {best_d}: {'✔' if success else '✘'} -> {nxt}")

            # Update true position and belief
            if success:
                true_pos = nxt
            belief.update(best_d, success)
            moves += 1

            # Safety break to avoid infinite loops
            if moves > 10 * L0_size:
                if verbose:
                    print(f"⚠️ stuck at iter {moves}; |L|={belief.size()}")
                break

        # End: belief size is 1 or safety break triggered
        if verbose and belief.is_localized():
            print(f"→ Localized at {belief.get_position()} in {moves} moves")
        return moves

def main():
    import numpy as np
    grid = np.loadtxt("maps/ship_deck.txt", dtype=int)
    gm   = GridMap(grid)
    p1 = Policy1(gm, model_path="data/models/estimator.pkl")
    true_start = random.choice(list(gm.graph.nodes()))
    moves = p1.localize(true_start, verbose=True)
    print(f"Policy1 localized in {moves} moves.")

if __name__ == "__main__":
    main()
