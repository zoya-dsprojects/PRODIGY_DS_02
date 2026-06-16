import pandas as pd

df = pd.read_csv("Titanic-Dataset.csv")

print("First 5 Rows:")
print(df.head())

print("\nDataset Information:")
print(df.info())

print("\nMissing Values:")
print(df.isnull().sum())

print("\nStatistical Summary:")
print(df.describe())
import pandas as pd

df = pd.read_csv("Titanic-Dataset.csv")

print("Missing Values Before Cleaning:")
print(df.isnull().sum())

df['Age'] = df['Age'].fillna(df['Age'].median())

df['Embarked'] = df['Embarked'].fillna(df['Embarked'].mode()[0])

df.drop('Cabin', axis=1, inplace=True)

print("\nMissing Values After Cleaning:")
print(df.isnull().sum())
import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("Titanic-Dataset.csv")

df['Age'] = df['Age'].fillna(df['Age'].median())
df['Embarked'] = df['Embarked'].fillna(df['Embarked'].mode()[0])
df.drop('Cabin', axis=1, inplace=True)

survival_gender = pd.crosstab(df['Sex'], df['Survived'])

survival_gender.plot(kind='bar')

plt.title('Survival by Gender')
plt.xlabel('Gender')
plt.ylabel('Number of Passengers')

plt.savefig('survival_by_gender.png')

plt.show()
plt.figure(figsize=(8,5))

plt.hist(df['Age'], bins=20)

plt.title('Age Distribution of Passengers')
plt.xlabel('Age')
plt.ylabel('Frequency')

plt.savefig('age_distribution.png')

plt.show()
survival_class = pd.crosstab(df['Pclass'], df['Survived'])

survival_class.plot(kind='bar')

plt.title('Passenger Class vs Survival')
plt.xlabel('Passenger Class')
plt.ylabel('Number of Passengers')

plt.savefig('class_vs_survival.png')

plt.show()
import seaborn as sns
plt.figure(figsize=(10,6))

numeric_df = df.select_dtypes(include=['number'])

sns.heatmap(
    numeric_df.corr(),
    annot=True,
    cmap='coolwarm'
    )

plt.title('Correlation Heatmap')
plt.savefig('correlation_heatmap.png')
plt.show()