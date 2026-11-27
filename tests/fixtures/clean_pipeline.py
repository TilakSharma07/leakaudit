import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GroupKFold, cross_val_score
from sklearn.ensemble import RandomForestClassifier

df = pd.read_csv("data.csv")
y = df.pop("label")
groups = df.pop("patient_id")

pipe = Pipeline([
    ("scale", StandardScaler()),
    ("select", SelectKBest(k=20)),
    ("clf", RandomForestClassifier(random_state=0)),
])
scores = cross_val_score(pipe, df, y, groups=groups, cv=GroupKFold(n_splits=5))
