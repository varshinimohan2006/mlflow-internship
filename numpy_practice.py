import numpy as np

a = np.array([1, 2, 3, 4, 5])
print("Array:", a, "Shape:", a.shape)

print(np.zeros((2,3)))
print(np.ones((2,2)))
print(np.arange(0, 10, 2))

b = np.array([[1,2],[3,4]])
print("Mean:", b.mean(), "Sum:", b.sum())
print("Transpose:\n", b.T)
print("Dot product:\n", b @ b)
print("Random:", np.random.rand(3))