from typing import Set, Tuple, Optional
from src.map import DIRS, GridMap

class Belief:
    
    # Maintains the set L of possible robot positions and updates it based
    # on movement outcomes (success or bump).
    
    def __init__(self, grid_map: GridMap, initial_positions: Optional[Set[Tuple[int,int]]] = None):
        
        #:param grid_map: An instance of GridMap for map info
        #:param initial_positions: Optional subset of positions to initialize L; if None, use all free cells
        
        self.map = grid_map
        if initial_positions is None:
            # start with every free cell
            self.L: Set[Tuple[int,int]] = set(grid_map.graph.nodes())
        else:
            self.L = set(initial_positions)

    def update(self, direction: str, success: bool) -> None:
        
        # Update belief set L after attempting to move in `direction`.
        # :param direction: One of 'N','S','E','W'
        # :param success: True if move succeeded, False if bumped into wall
        
        dx, dy = DIRS[direction]
        new_L: Set[Tuple[int,int]] = set()

        for (x, y) in self.L:
            nx, ny = x + dx, y + dy
            # check if neighbor is within grid and free
            in_bounds = (0 <= nx < self.map.height and 0 <= ny < self.map.width)
            is_free = in_bounds and self.map.grid[nx, ny] == 0

            if success:
                # only keep positions that would allow movement
                if is_free:
                    new_L.add((nx, ny))
            else:
                # only keep positions that would cause a bump
                if not is_free:
                    new_L.add((x, y))

        self.L = new_L

    def size(self) -> int:
        #Return the number of possible positions.
        return len(self.L)

    def is_localized(self) -> bool:
        #Check if belief has collapsed to a single position.
        return self.size() == 1

    def get_position(self) -> Tuple[int,int]:
        
        #Return the unique position if localized; else raise error.
        
        if not self.is_localized():
            raise ValueError("Belief not yet localized: size = {}".format(self.size()))
        return next(iter(self.L))

    def positions(self) -> Set[Tuple[int,int]]:
        
        #Return a copy of current belief set.
        
        return set(self.L)
