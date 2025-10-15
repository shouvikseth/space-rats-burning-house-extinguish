import numpy as np
import networkx as nx

# Define the 4 cardinal directions
DIRS = {
    'N': (-1,  0),
    'S': ( 1,  0),
    'E': ( 0,  1),
    'W': ( 0, -1),
}

class GridMap:
    def __init__(self, grid: np.ndarray):
        
        # grid: 2D numpy array where 0 = free cell, 1 = wall
        
        self.grid = grid
        self.height, self.width = grid.shape
        self.graph = self._build_graph()

    @classmethod
    def from_npy(cls, path: str):
        grid = np.load(path)
        return cls(grid)

    @classmethod
    def from_txt(cls, path: str):
        # expects space‑separated 0/1 per line
        grid = np.loadtxt(path, dtype=int)
        return cls(grid)

    def _build_graph(self) -> nx.Graph:
        G = nx.Graph()
        for x in range(self.height):
            for y in range(self.width):
                if self.grid[x, y] != 0:
                    continue
                G.add_node((x, y))
                # add edges to free neighbors
                for dx, dy in DIRS.values():
                    nx_, ny_ = x + dx, y + dy
                    if (
                        0 <= nx_ < self.height and
                        0 <= ny_ < self.width and
                        self.grid[nx_, ny_] == 0
                    ):
                        G.add_edge((x, y), (nx_, ny_))
        return G

    def shortest_path(self, start: tuple, goal: tuple) -> list[str]:
        
        # Returns the list of moves (e.g. ['N','N','E',...]) from start to goal.
        # Raises nx.NetworkXNoPath if unreachable.
        
        node_path = nx.shortest_path(self.graph, source=start, target=goal)
        moves = []
        for (x1, y1), (x2, y2) in zip(node_path, node_path[1:]):
            dx, dy = x2 - x1, y2 - y1
            # find which direction that corresponds to
            for d, (ddx, ddy) in DIRS.items():
                if (dx, dy) == (ddx, ddy):
                    moves.append(d)
                    break
            else:
                raise ValueError(f"Invalid step from {(x1,y1)} to {(x2,y2)}")
        return moves


if __name__ == "__main__":
    gm = GridMap.from_txt("../maps/ship_deck.txt")
    start = (5, 5)
    goal  = (0, 0)
    path  = gm.shortest_path(start, goal)
    print(f"Path from {start} to {goal}: {path}")
