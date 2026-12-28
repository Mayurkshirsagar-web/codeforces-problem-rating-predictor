import pickle
from pathlib import Path

import numpy as np
from fastapi import FastAPI
from pydantic import BaseModel
import uvicorn

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "model" / "model.bin"

with open(MODEL_PATH, "rb") as f:
    SETTINGS = pickle.load(f)


class Problem(BaseModel):
    index: str              # "A", "B", "C1" ...
    tags: list[str]         # ["dp", "greedy"]
    solved_count: int       # lifetime solves from the problemset page
    contest_id: int
    has_points: bool        # does the problem have a points value


app = FastAPI(title="Codeforces Problem Rating Predictor")


def build_row(p: Problem):
    index = p.index if p.index in SETTINGS["common_index"] else "other"
    row = {
        "index": index,
        "has_points": int(p.has_points),
        "solvedCount": float(np.log1p(p.solved_count)),
        "age": max(1, SETTINGS["max_contest"] - p.contest_id + 1),
    }
    for t in SETTINGS["tags"]:
        row["tag_" + t] = int(t in p.tags)
    return row


def predict_rating(p: Problem):
    X = SETTINGS["dv"].transform([build_row(p)])
    return float(SETTINGS["model"].predict(X)[0])


@app.get("/")
def home():
    return {"status": "ok"}


@app.post("/predict")
def predict(problem: Problem):
    rating = predict_rating(problem)
    return {
        "predicted_rating": round(rating, 1),
        "rounded_to_100": int(round(rating / 100) * 100),
    }


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=9696)