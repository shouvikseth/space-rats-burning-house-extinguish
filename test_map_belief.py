
import numpy as np
from src.map import GridMap
from src.belief import Belief
#Function to Test localization

grid = np.array([
    [0,1,0],
    [0,0,0],
    [1,0,1]
])
gm = GridMap(grid)
print("Free cells in graph:", sorted(gm.graph.nodes()))


#Test shortest_path:
try:
    p = gm.shortest_path((0,0), (2,1))
    print("Path (0,0) → (2,1):", p)
    # One possible output: ['S','S','E']
except Exception as e:
    print("Shortest‑path failed:", e)

# Test belief initialization & update:
b = Belief(gm)
print("Initial belief size:", b.size())  

# Simulate a successful move South from true unknown pos
b.update('S', success=True)
print("Belief after S‑success:", sorted(b.positions()))

# Then simulate an East bump
b.update('E', success=False)
print("Belief after E‑bump:", sorted(b.positions()))


# Finally, check if localization (size==1)
print("Localized?", b.is_localized())
if b.is_localized():
    print("Position is", b.get_position())

if __name__ == "__main__":
    from src.map import GridMap
    from src.policy0 import Policy0
    import numpy as np

    # build the same 3×3 test map
    grid = np.array([[0,1,0],[0,0,0],[1,0,1]])
    gm = GridMap(grid)

    # choose a corner as target
    target = (0,0)
    policy = Policy0(gm, target)

    # try with a specific true start and full initial belief
    moves = policy.localize(true_start=(2,1))
    print(f"Localized in {moves} moves.")
