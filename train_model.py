import pandas as pd
from sklearn.ensemble import RandomForestClassifier
import joblib

data = {
    "followers":[100,10,5000,5,300,800,50,2000],
    "following":[200,1000,300,2000,350,500,800,400],
    "posts":[50,2,200,1,80,100,5,150],
    "account_age":[365,10,1000,5,400,700,20,900],
    "label":[0,1,0,1,0,0,1,0]
}

df = pd.DataFrame(data)

X = df[["followers","following","posts","account_age"]]
y = df["label"]

model = RandomForestClassifier()
model.fit(X,y)

joblib.dump(model,"model.pkl")

print("Model created successfully")