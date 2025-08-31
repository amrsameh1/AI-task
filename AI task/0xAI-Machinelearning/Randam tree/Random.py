import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, confusion_matrix, ConfusionMatrixDisplay

# Load dataset
df = pd.read_csv("train_Data.csv")
df = df.drop(columns=["Unnamed: 0"], errors='ignore')

# EDA
print(df.head())
print(df.info())
print(df.describe())
sns.countplot(x='diabetes', data=df)
plt.title("Diabetes Distribution")
plt.show()

# Preprocessing
le = LabelEncoder()
for col in ["gender", "smoking_history"]:
    df[col] = le.fit_transform(df[col])

X = df.drop("diabetes", axis=1)
y = df["diabetes"]

scaler = StandardScaler()
X = pd.DataFrame(scaler.fit_transform(X), columns=X.columns)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# Random Forest
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

# Evaluation
print("F1 Score:", f1_score(y_test, y_pred))
cm = confusion_matrix(y_test, y_pred)
ConfusionMatrixDisplay(cm, display_labels=["No Diabetes", "Diabetes"]).plot(cmap="Oranges")
plt.title("Random Forest Confusion Matrix")
plt.show()
