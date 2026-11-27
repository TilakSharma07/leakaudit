import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

df = pd.read_csv("data.csv")
y = df.pop("label")
X = df.drop(columns=["patient_id"])

scaler = StandardScaler()
Xs = scaler.fit_transform(X)

sel = SelectKBest(k=20)
Xs = sel.fit_transform(Xs, y)

X_train, X_test, y_train, y_test = train_test_split(Xs, y, test_size=0.2)

clf = RandomForestClassifier(random_state=0)
clf.fit(X_train, y_train)
