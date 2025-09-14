# Complete analysis of Iris dataset
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris
import numpy as np

# Set style
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

# Load data
try:
    iris = load_iris()
    df = pd.DataFrame(iris.data, columns=iris.feature_names)
    df['species'] = iris.target
    df['species'] = df['species'].map({0: 'setosa', 1: 'versicolor', 2: 'virginica'})
    print("Dataset loaded successfully!")
except Exception as e:
    print(f"Error: {e}")

# Exploration
print("First 5 rows:")
print(df.head())
print("\nMissing values:", df.isnull().sum().sum())

# Analysis
print("\nBasic statistics:")
print(df.describe())
print("\nGrouped by species:")
print(df.groupby('species').mean())

# Visualizations
fig, axes = plt.subplots(2, 2, figsize=(15, 12))
fig.suptitle('Iris Dataset Analysis', fontsize=16)

# Line chart
for species in df['species'].unique():
    species_data = df[df['species'] == species]
    axes[0,0].plot(species_data.index[:30], species_data['sepal length (cm)'][:30], label=species)
axes[0,0].set_title('Sepal Length Trend')
axes[0,0].legend()

# Bar chart
means = df.groupby('species').mean()
x = np.arange(3)
axes[0,1].bar(x - 0.2, means['sepal length (cm)'], 0.2, label='Sepal Length')
axes[0,1].bar(x, means['sepal width (cm)'], 0.2, label='Sepal Width')
axes[0,1].bar(x + 0.2, means['petal length (cm)'], 0.2, label='Petal Length')
axes[0,1].set_xticks(x)
axes[0,1].set_xticklabels(means.index)
axes[0,1].legend()

# Histogram
axes[1,0].hist(df['sepal length (cm)'], bins=15, alpha=0.7)
axes[1,0].axvline(df['sepal length (cm)'].mean(), color='red', linestyle='--')
axes[1,0].set_title('Sepal Length Distribution')

# Scatter plot
colors = {'setosa': 'red', 'versicolor': 'green', 'virginica': 'blue'}
for species in df['species'].unique():
    species_data = df[df['species'] == species]
    axes[1,1].scatter(species_data['sepal length (cm)'], species_data['petal length (cm)'], 
                     label=species, alpha=0.7, c=colors[species])
axes[1,1].set_title('Sepal vs Petal Length')
axes[1,1].legend()

plt.tight_layout()
plt.show()

print("Analysis complete! All visualizations created successfully.")