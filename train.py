import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import joblib
import json
import os

df = pd.read_csv(os.path.join("housing.csv"))
df = df.drop_duplicates().reset_index(drop=True)
df = df.dropna()

df = df[(df["build_year"] >= 1800) & (df["build_year"] <= 2025)]
df = df[(df["life_sq"] > 0) & (df["life_sq"] <= df["full_sq"])]
df = df[(df["kitch_sq"] > 0) & (df["kitch_sq"] < df["life_sq"])]
df = df[(df["floor"] > 0) & (df["floor"] <= df["max_floor"])]

Q1 = df["price_doc"].quantile(0.01)
Q3 = df["price_doc"].quantile(0.99)
df = df[(df["price_doc"] >= Q1) & (df["price_doc"] <= Q3)]

DROP = ["material", "sub_area", "radiation", "detention", "price_doc"]
feature_names = [c for c in df.columns if c not in DROP]

X = df[feature_names].values.astype("float32")
y = df["price_doc"].values.astype("float32").reshape(-1, 1)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

scaler_X = StandardScaler()
scaler_y = StandardScaler()
X_train_sc = scaler_X.fit_transform(X_train)
X_test_sc  = scaler_X.transform(X_test)
y_train_sc = scaler_y.fit_transform(y_train)
y_test_sc  = scaler_y.transform(y_test)

X_train_t = torch.tensor(X_train_sc)
X_test_t  = torch.tensor(X_test_sc)
y_train_t = torch.tensor(y_train_sc)
y_test_t  = torch.tensor(y_test_sc)

model = nn.Linear(X_train_t.shape[1], 1)
criterion = nn.MSELoss()
optimizer = torch.optim.SGD(model.parameters(), lr=0.01)

for epoch in range(500):
    model.train()
    loss = criterion(model(X_train_t), y_train_t)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

model.eval()
with torch.no_grad():
    y_pred_t = model(X_test_t)
    mse = criterion(y_pred_t, y_test_t).item()
    y_real = scaler_y.inverse_transform(y_test_sc)
    y_pred = scaler_y.inverse_transform(y_pred_t.numpy())
    mae = np.abs(y_real - y_pred).mean()
    print(f"\nTest MSE: {mse:.4f}  MAE: {mae:,.0f} руб.")

torch.save(model.state_dict(), "artifacts/model.pt")
joblib.dump(scaler_X, "artifacts/scaler_X.pkl")
joblib.dump(scaler_y, "artifacts/scaler_y.pkl")
with open("artifacts/feature_names.json", "w") as f:
    json.dump(feature_names, f, ensure_ascii=False)