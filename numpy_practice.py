import numpy as np
import pandas as pd

# 1. Arrays: 1D, 2D, 3D
a1 = np.array([1, 2, 3, 4, 5])
a2 = np.array([[1, 2], [3, 4]])
a3 = np.array([[[1, 2], [3, 4]], [[5, 6], [7, 8]]])
print("1D shape:", a1.shape, "2D shape:", a2.shape, "3D shape:", a3.shape)

# 2. Broadcasting + Vectorised (no loops)
print("Broadcasting:", a2 + 10)  # adds 10 to every element
print("Vectorised:", a1 * 2)     # no for loop needed
print("Matrix Multiplication:\n", a2 @ a2)

# 3. Stats on real CSV
# Create a small CSV first
df = pd.DataFrame({"age": [20, 22, 25, 30, 35], "score": [80, 85, 88, 92, 95]})
df.to_csv("students.csv", index=False)

data = pd.read_csv("students.csv")
print("Mean:\n", data.mean(numeric_only=True))
print("Std:\n", data.std(numeric_only=True))
print("Correlation:\n", data.corr(numeric_only=True))