import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import os

# Create images folder if it doesn't exist
if not os.path.exists("images"):
    os.makedirs("images")

# Load dataset
titanic = sns.load_dataset("titanic")

print("=" * 50)
print("FIRST 5 ROWS")
print("=" * 50)
print(titanic.head())

print("\n" + "=" * 50)
print("DATASET INFO")
print("=" * 50)
print(titanic.info())

print("\n" + "=" * 50)
print("MISSING VALUES")
print("=" * 50)
print(titanic.isnull().sum())

# Data Cleaning
titanic["age"] = titanic["age"].fillna(titanic["age"].median())
titanic.dropna(subset=["embark_town"], inplace=True)

# ------------------------------------------
# Survival Count
# ------------------------------------------

plt.figure(figsize=(6, 4))
sns.countplot(data=titanic, x="survived")
plt.title("Survival Count")
plt.savefig("images/survival_count.png")
plt.show()

# ------------------------------------------
# Survival by Gender
# ------------------------------------------

plt.figure(figsize=(6, 4))
sns.countplot(data=titanic, x="sex", hue="survived")
plt.title("Survival by Gender")
plt.savefig("images/survival_by_gender.png")
plt.show()

# ------------------------------------------
# Survival by Class
# ------------------------------------------

plt.figure(figsize=(6, 4))
sns.countplot(data=titanic, x="class", hue="survived")
plt.title("Survival by Passenger Class")
plt.savefig("images/survival_by_class.png")
plt.show()

# ------------------------------------------
# Age Distribution
# ------------------------------------------

plt.figure(figsize=(8, 5))
sns.histplot(data=titanic, x="age", bins=20, kde=True)
plt.title("Age Distribution")
plt.savefig("images/age_distribution.png")
plt.show()

# ------------------------------------------
# Fare Distribution
# ------------------------------------------

plt.figure(figsize=(8, 5))
sns.histplot(data=titanic, x="fare", bins=30)
plt.title("Fare Distribution")
plt.savefig("images/fare_distribution.png")
plt.show()

# ------------------------------------------
# Age vs Fare
# ------------------------------------------

plt.figure(figsize=(8, 5))
sns.scatterplot(data=titanic, x="age", y="fare")
plt.title("Age vs Fare")
plt.savefig("images/age_vs_fare.png")
plt.show()

# ------------------------------------------
# Fare by Passenger Class
# ------------------------------------------

plt.figure(figsize=(8, 5))
sns.boxplot(data=titanic, x="class", y="fare")
plt.title("Fare by Passenger Class")
plt.savefig("images/fare_by_class.png")
plt.show()

# ------------------------------------------
# Correlation Heatmap
# ------------------------------------------

corr = titanic.select_dtypes(include="number").corr()

plt.figure(figsize=(10, 8))
sns.heatmap(corr, annot=True, cmap="coolwarm")
plt.title("Correlation Heatmap")
plt.savefig("images/correlation_heatmap.png")
plt.show()

# ------------------------------------------
# Pairplot
# ------------------------------------------

sns.pairplot(
    titanic[
        ["survived", "age", "fare", "pclass"]
    ],
    hue="survived"
)

plt.savefig("images/pairplot.png")
plt.show()

# ------------------------------------------
# Survival Rate
# ------------------------------------------

survival_rate = titanic["survived"].mean() * 100

print("\n" + "=" * 50)
print(f"SURVIVAL RATE: {survival_rate:.2f}%")
print("=" * 50)

print("\nProject Completed Successfully!")
print("Graphs saved inside the 'images' folder.")