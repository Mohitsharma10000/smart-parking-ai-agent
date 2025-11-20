import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import linear_sum_assignment

# -------------------------------------
# SIMPLE SMART PARKING ALLOCATION AGENT
# -------------------------------------

np.random.seed(1)

num_cars = 10                # number of cars  
rows = 4                     # parking grid rows  
cols = 5                     # parking grid columns
num_slots = rows * cols

# ---- Random car positions (x,y) in a 10x10 city ----
car_pos = np.random.rand(num_cars, 2) * 10

# ---- Parking slot positions on a simple grid ----
slot_pos = []
for r in range(rows):
    for c in range(cols):
        slot_pos.append([r * 2, c * 2])   # spacing = 2 units

slot_pos = np.array(slot_pos)

# ---- Cost matrix (distance car → slot) ----
cost = np.zeros((num_cars, num_slots))
for i in range(num_cars):
    for j in range(num_slots):
        cost[i][j] = np.linalg.norm(car_pos[i] - slot_pos[j])

# ---- Hungarian Algorithm (Optimal Match) ----
car_idx, slot_idx = linear_sum_assignment(cost)

# ---- Slot usage count ----
usage = np.zeros(num_slots, dtype=int)
for s in slot_idx:
    usage[s] += 1

# ---- Convert to heatmap grid ----
heatmap = usage.reshape(rows, cols)

# ---- Print assignments ----
print("Car_ID -> Slot_ID (row, col)")
for c, s in zip(car_idx, slot_idx):
    r = s // cols
    c2 = s % cols
    print(f"{c} -> {s}  ({r},{c2})")

# ---- Heatmap ----
plt.imshow(heatmap, cmap="viridis")
plt.colorbar(label="No. of Cars Assigned")
plt.title("Parking Usage Heatmap")
plt.xlabel("Column")
plt.ylabel("Row")
plt.show()
