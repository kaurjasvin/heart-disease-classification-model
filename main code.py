#import libraries
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from imblearn.over_sampling import SMOTE
import joblib

df = pd.read_csv("Heart Attack.csv")

# ensure gender column is numeric (already 0/1)
df["gender"] = df["gender"].astype(float)

X = df.drop(["class"], axis=1)
y = df["class"]

x_train, x_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

lr = LogisticRegression(max_iter=2000)
lr.fit(x_train, y_train)

print("Manual test:", lr.predict([[64,1,70,120,55,270,13.87,0.122]])[0])

print("Accuracy:", accuracy_score(y_test, lr.predict(x_test)) * 100, "%")

joblib.dump(lr, "./models/model.pkl")
print("Model saved successfully!")
