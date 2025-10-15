
# Baseline localization policy π₀: herds belief-state hypotheses to a fixed target.
import random
from src.map     import GridMap, DIRS
from src.belief  import Belief

class Policy0:
    def __init__(self, grid_map: GridMap, target: tuple[int,int]):
        # Initialize Policy0 with a map and a fixed target cell.
        self.map    = grid_map       # GridMap object with .grid, .height, .width, .graph, .shortest_path
        self.target = target         # target cell used in shortest-path planning

    def localize(
        self,
        true_start: tuple[int,int],
        initial_positions: set[tuple[int,int]] = None,
        verbose: bool = False
    ) -> int:
        
        # Run one localization trial under Policy0.
        # Returns:
        #- moves: total number of actions taken to collapse belief to a singleton
        
        # Initialize belief over positions
        belief   = Belief(self.map, initial_positions)
        # True position used for simulating bump/success
        true_pos = true_start
        # Counter for number of moves executed
        moves    = 0

        # Continue until belief set size is 1 (localized)
        while not belief.is_localized():
            # 1. Sample a random hypothesis from the current belief set
            candidate = random.choice(tuple(belief.positions()))
            # 2. Plan shortest path from candidate to the fixed target
            path      = self.map.shortest_path(candidate, self.target)

            if verbose:
                print(f"\nCandidate hypothesis: {candidate}")
                print(f"Planned path to target {self.target}: {path}")
                print(f"Belief before moves: {belief.positions()}")

            # 3. Execute each move along the path
            for m in path:
                # Convert direction letter to (dx,dy)
                dx, dy = DIRS[m]
                # Compute the simulated next true position
                nxt = (true_pos[0] + dx, true_pos[1] + dy)
                # Determine if move succeeds (in-bounds and free)
                success = (
                    0 <= nxt[0] < self.map.height and
                    0 <= nxt[1] < self.map.width  and
                    self.map.grid[nxt] == 0
                )

                if verbose:
                    print(f"Attempting move {m}: {'Success' if success else 'Bump'} at {nxt}")

                # Update true position on success
                if success:
                    true_pos = nxt

                # Update belief set based on move and observation
                belief.update(m, success)
                moves += 1

                if verbose:
                    print(f"Belief after update: {belief.positions()}")

                # If localized mid-path, break out
                if belief.is_localized():
                    break

        # End of while loop: belief is a singleton
        if verbose:
            final_pos = belief.get_position()
            print(f"\nLocalized at {final_pos} in {moves} moves")

        return moves
