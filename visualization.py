import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

# Load Iris without sklearn - using seaborn
df = sns.load_dataset('iris')

# 1. Distribution
plt.figure(figsize=(8,4))
sns.histplot(data=df, x='sepal_length', hue='species', kde=True)
plt.title('Distribution - Sepal Length by Species')
plt.savefig('dist_plot.png')
plt.show()

# 2. Correlation Heatmap
plt.figure(figsize=(7,5))
sns.heatmap(df.corr(numeric_only=True), annot=True, cmap='coolwarm')
plt.title('Correlation Heatmap - Iris Features')
plt.savefig('corr_plot.png')
plt.show()

# 3. Loss Trend
np.random.seed(42)
epochs = list(range(1, 21))
train_loss = [2.5 * np.exp(-0.15 * e) + 0.05 * np.random.randn() for e in epochs]
val_loss = [2.8 * np.exp(-0.12 * e) + 0.05 * np.random.randn() for e in epochs]
plt.figure(figsize=(8,4))
plt.plot(epochs, train_loss, label='Train Loss', marker='o')
plt.plot(epochs, val_loss, label='Val Loss', marker='s')
plt.xlabel('Epochs'); plt.ylabel('Loss')
plt.title('Training vs Validation Loss')
plt.legend(); plt.grid(True)
plt.savefig('loss_plot.png')
plt.show()
print("Done - 3 plots created!")