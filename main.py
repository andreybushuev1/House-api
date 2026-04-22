import json
import joblib
import numpy as np
import torch
import torch.nn as nn
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel

app = FastAPI(title="Housing Price Predictor")

with open("artifacts/feature_names.json") as f:
    FEATURE_NAMES: list[str] = json.load(f)

scaler_X = joblib.load("artifacts/scaler_X.pkl")
scaler_y = joblib.load("artifacts/scaler_y.pkl")

model = nn.Linear(len(FEATURE_NAMES), 1)
model.load_state_dict(torch.load("artifacts/model.pt", weights_only=True))
model.eval()

class HouseFeatures(BaseModel):
    full_sq: float
    life_sq: float
    floor: float
    max_floor: float
    build_year: float
    num_room: float
    kitch_sq: float
    area_m: float
    metro_min_walk: float
    metro_km_walk: float
    metro_min_avto: float
    metro_km_avto: float
    mkad_km: float
    kremlin_km: float
    green_part_1000: float
    prom_part_1000: float
    office_count_1000: float
    trc_count_1000: float
    leisure_count_1000: float
    green_zone_part: float
    indust_part: float
    preschool: float
    school: float
    healthcare: float
    shopping: float
    office: float
    elder: float
    young: float
    work: float
    field_0_6_age: float   # 0_6_age
    field_7_14_age: float  # 7_14_age

    def to_array(self) -> np.ndarray:
        mapping = {
            "full_sq": self.full_sq,
            "life_sq": self.life_sq,
            "floor": self.floor,
            "max_floor": self.max_floor,
            "build_year": self.build_year,
            "num_room": self.num_room,
            "kitch_sq": self.kitch_sq,
            "area_m": self.area_m,
            "metro_min_walk": self.metro_min_walk,
            "metro_km_walk": self.metro_km_walk,
            "metro_min_avto": self.metro_min_avto,
            "metro_km_avto": self.metro_km_avto,
            "mkad_km": self.mkad_km,
            "kremlin_km": self.kremlin_km,
            "green_part_1000": self.green_part_1000,
            "prom_part_1000": self.prom_part_1000,
            "office_count_1000": self.office_count_1000,
            "trc_count_1000": self.trc_count_1000,
            "leisure_count_1000": self.leisure_count_1000,
            "green_zone_part": self.green_zone_part,
            "indust_part": self.indust_part,
            "preschool": self.preschool,
            "school": self.school,
            "healthcare": self.healthcare,
            "shopping": self.shopping,
            "office": self.office,
            "elder": self.elder,
            "young": self.young,
            "work": self.work,
            "0_6_age": self.field_0_6_age,
            "7_14_age": self.field_7_14_age,
        }
        return np.array([mapping[f] for f in FEATURE_NAMES], dtype="float32")


class PredictResponse(BaseModel):
    price: float
    price_formatted: str


@app.get("/", include_in_schema=False)
def root():
    return FileResponse("static/index.html")


@app.post("/predict", response_model=PredictResponse)
def predict(features: HouseFeatures):
    try:
        x = features.to_array().reshape(1, -1)
        x_sc = scaler_X.transform(x)
        x_t = torch.tensor(x_sc, dtype=torch.float32)
        with torch.no_grad():
            y_sc = model(x_t).numpy()
        price = float(scaler_y.inverse_transform(y_sc)[0, 0])
        return PredictResponse(
            price=price,
            price_formatted=f"{price:,.0f} руб.".replace(",", " "),
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/features", include_in_schema=False)
def get_features():
    return {"features": FEATURE_NAMES}
