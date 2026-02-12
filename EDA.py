import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
df = pd.read_csv("intern data realistic.csv")
print(df.head())
print(df.info())
print(df.isnull().sum())
print(df.shape)
print(df.describe())
#target variable distibution
sns.countplot(x="Performance_Status", data=df)
plt.title("Distribution of Intern Performance")
plt.show()
#correlation matrix
plt.figure(figsize=(10,6))
sns.heatmap(df.corr(numeric_only=True), annot=True, cmap="coolwarm")
plt.title("Correlation Matrix")
plt.show()




