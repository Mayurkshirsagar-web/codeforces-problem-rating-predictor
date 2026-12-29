<div align="center">
 
# Codeforces Problem Rating Predictor
 
An end-to-end machine learning project that estimates how hard a Codeforces problem is. From a problem's tags, its position in the contest, its solve count and the age of its contest, it predicts the difficulty rating (800 to 3500). A tuned XGBoost model sits behind a FastAPI service on Render, and a small Streamlit app on top lets anyone try it.
 
<a href="https://codeforces-problem-rating-predictor-h63rjhdyxq5spbckpxemfj.streamlit.app/"><img alt="Try the live demo" src="https://img.shields.io/badge/TRY%20THE%20LIVE%20DEMO-FF4B4B?style=for-the-badge"></a>
 
[Live Demo](https://codeforces-problem-rating-predictor-h63rjhdyxq5spbckpxemfj.streamlit.app/) | [API Docs](https://codeforces-problem-rating-predictor.onrender.com/docs) | [Problem](#1-problem) | [Results](#6-results) | [Run Locally](#11-running-it-locally) | [Docker](#12-docker) | [Deployment](#13-cloud-deployment)
 
<img alt="Python 3.11" src="https://img.shields.io/badge/PYTHON-3.11-3776AB?style=flat-square&logo=python&logoColor=white">
<img alt="scikit-learn" src="https://img.shields.io/badge/SCIKIT--LEARN-1.9-F7931E?style=flat-square&logo=scikitlearn&logoColor=white">
<img alt="XGBoost" src="https://img.shields.io/badge/XGBOOST-3.2-189FDD?style=flat-square">
<img alt="FastAPI" src="https://img.shields.io/badge/FASTAPI-API-009688?style=flat-square&logo=fastapi&logoColor=white">
<img alt="Streamlit" src="https://img.shields.io/badge/STREAMLIT-APP-FF4B4B?style=flat-square&logo=streamlit&logoColor=white">
<img alt="Docker" src="https://img.shields.io/badge/DOCKER-READY-2496ED?style=flat-square&logo=docker&logoColor=white">
<img alt="Render" src="https://img.shields.io/badge/API%20ON-RENDER-46E3B7?style=flat-square">
<img src="images/streamlit-demo.png" alt="Streamlit app predicting the rating of Codeforces problem 28C" width="600">
 
</div>
 
## Quick Links
 
| Resource | Link |
|---|---|
| Live app (Streamlit) | [codeforces-problem-rating-predictor...streamlit.app](https://codeforces-problem-rating-predictor-h63rjhdyxq5spbckpxemfj.streamlit.app/) (free hosting, the first visit after a pause is slow) |
| Live API (Render) | [codeforces-problem-rating-predictor.onrender.com](https://codeforces-problem-rating-predictor.onrender.com) with interactive docs at [/docs](https://codeforces-problem-rating-predictor.onrender.com/docs) |
| Notebook (EDA and training) | [Notebooks/training.ipynb](Notebooks/training.ipynb) |
| Dataset | [Codeforces All Problems Dataset (Kaggle)](https://www.kaggle.com/datasets/mdshoaibabdullahkhan/codeforces-all-problems-dataset) |
 
## At a Glance
 
| Test MAE | R² | Predictions within ±200 | Problems used |
|:---:|:---:|:---:|:---:|
| **138 rating points** | **0.931** | **76.8%** | **9,268** |
 
## Contents
 
1. [Problem](#1-problem)
2. [Dataset and cleaning](#2-dataset-and-cleaning)
3. [Exploratory data analysis](#3-exploratory-data-analysis)
4. [Features](#4-features)
5. [Model training](#5-model-training)
6. [Results](#6-results)
7. [Limitations](#7-limitations)
8. [Project layout and scripts](#8-project-layout-and-scripts)
9. [Installation](#9-installation)
10. [Reproducibility](#10-reproducibility)
11. [Running it locally](#11-running-it-locally)
12. [Docker](#12-docker)
13. [Cloud deployment](#13-cloud-deployment)
14. [Credits](#14-credits)
 
## 1. Problem
 
The situation. Every problem on Codeforces has a difficulty rating between 800 and 3500, and many people use it to choose what to practise next. But a rating only exists after a problem has been used in a contest and enough people have attempted it, and some problems never get one (172 of the 9,440 distinct problems in this dataset have none). For those, all that is left are public hints: the tags, where the problem sat in its contest, and how many people solved it.
 
What this project does. It learns how those public details relate to the official rating, using about 9,300 rated problems, and then predicts a rating from the details alone. The model is served as an API, and a Streamlit page puts a simple form on top of it.
 
| | |
|---|---|
| Input | the problem's tags, its index (A, B, C1 ...), its solve count, its contest id, and whether it has points |
| Output | the predicted rating, plus the same value rounded to the nearest 100 (JSON) |
 
Why it is useful.
 
1. Unrated problems: get a reasonable estimate where no official rating exists yet.
2. Sanity check: compare a rating you see with what the data would suggest.
3. Understanding: the analysis in section 3 shows which signals actually carry difficulty (solve count and the position in the contest matter most, tags add smaller gains).
 
How I measure success. This is a regression problem, so I report four numbers: MAE (the average miss, in rating points), RMSE (punishes big misses more), R² (share of the variation explained) and "within ±200" (Codeforces ratings move in steps of 100, so ±200 is two steps). Always guessing the average rating gives an MAE of about 603, which is the baseline to beat. The final model reaches an MAE of 138 and R² of 0.931 on a test set it never saw during tuning.
 
Scope. The data is a snapshot of Codeforces problems (contest ids up to 2010) taken about two years ago. Solve count is the lifetime count from the problemset page, so the model is built for problems that have already collected solves. See [Limitations](#7-limitations) before using it for anything serious.
 
### How the pieces fit together
 
![architecture diagram: data preparation and training, packaging, deployment](images/architecture.png)
 
The training side produces one file, `model/model.bin`, which holds the XGBoost model, the encoder and the settings the API needs. The Docker image wraps that file with a FastAPI app and runs on Render. The Streamlit app is a separate, light front end that only sends the form values to the API and shows the answer. It does not contain the model.
 
## 2. Dataset and cleaning
 
**Codeforces All Problems Dataset**, shared on Kaggle by mdshoaibabdullahkhan: <https://www.kaggle.com/datasets/mdshoaibabdullahkhan/codeforces-all-problems-dataset>. The data comes from Codeforces itself, and I committed the raw CSV in `data/raw/cf-problems.csv` so the project runs without any download.
 
Columns used or checked: `contestId`, `index`, `points`, `rating`, `solvedCount`, `tags` (plus `name`, `problemId`, `type` and an old row number, which are dropped).
 
| Step | Rows left |
|---|---|
| Raw file | 9,466 |
| Drop repeated rows (same `problemId`) | 9,440 (26 removed) |
| Drop problems with no rating (the target) | **9,268** (172 removed) |
 
What else was decided, and why:
 
- **Same name does not mean same problem.** Names like "Hard Version" and "Easy Version" are different problems, so I did not drop rows by name alone. A second check on name + rating + tags found no further real repeats.
- **Dropped columns.** `type` has one value only, `name` is free text, `problemId` is just contest + index, and the old row number carries nothing. `contestId` is used once to build `age` and then dropped.
- **Points.** About 31% of problems have no points (many newer rounds do not use them), which means "no points system", not "unknown". So I did not fill in an average. It becomes a yes/no feature, `has_points`.
 
The final table has 9,268 problems. Ratings run from 800 to 3500 (average about 1,855, and 800 is the most common value at 9.3%).
 
**Split.** Random split with seed 42: **60% train / 20% validation / 20% test** (5,560 / 1,854 / 1,854 problems). Models are compared on validation, and the test set is used once at the end.
 
## 3. Exploratory data analysis
 
Done in the first half of [`Notebooks/training.ipynb`](Notebooks/training.ipynb).
 
`solvedCount` is very skewed: most problems have a few thousand solves, a few have hundreds of thousands. A `log1p` transform makes it much easier to read and helps the linear model.
 
![solved count before and after log1p](images/solved_count.png)
 
**Numerical features (correlation with rating)**
 
![correlation heatmap of rating, age, solvedCount and has_points](images/heatmap.png)
 
- `solvedCount` has a strong negative correlation with rating (**-0.89**): the fewer people solve a problem, the harder it is. It is by far the strongest single feature.
- `has_points` is weakly positive (0.13) and `age` is almost zero (0.03).
- `age` goes slightly down with `solvedCount` (-0.17): older contests have somewhat fewer solves, probably because the Codeforces user base grew over time. So `age` mostly marks the era a problem comes from.
- `has_points` goes with `age` (0.24), which fits: points are more common in older contests.
 
**Categorical features (mutual information with rating)**
 
![mutual information of index and tag columns with rating](images/mutual-info.png)
 
- `index` is the most informative group: `index_A` (0.19), `index_B` (0.09), `index_E` (0.08) and `index_D` (0.06). Where a problem sits in a contest says a lot about its difficulty.
- Tags are weaker on their own. The best is `tag_implementation` (0.07), and a few (`tag_math`, `tag_strings`, `tag_number theory`, `tag_games`) score about 0 individually.
- Some `index` values are very rare (`D3`, `F3`, `O` and `R` appear once, `G3` twice).
 
**Decisions from this.** Keep all tag columns (a tag that adds nothing alone can still help in combination, and the models can ignore weak ones), group rare `index` values into `other`, and use `log1p(solvedCount)`.
 
## 4. Features
 
| Feature | Type | How it is built |
|---|---|---|
| `tags` | 37 yes/no columns | One column per tag (`tag_dp`, `tag_greedy`, ...) |
| `index` | categorical | Position in the contest (A, B, C1 ...). Values with fewer than 10 training rows become `other`: 27 values are kept, out of 41 |
| `has_points` | 0 or 1 | 1 if the problem has a points value |
| `solvedCount` | numerical | `log1p` of the solve count (the processed CSV stores the logged value under this name) |
| `age` | numerical | `2010 - contestId + 1`, so the newest contest in the data has age 1. Marks the era of the problem |
 
Categorical columns are turned into numbers with scikit-learn's `DictVectorizer`, fitted on training rows only. That gives 68 input columns in total. The rule for rare `index` values is also learned from training rows only, so nothing leaks from the test set.
 
## 5. Model training
 
Done in [`Notebooks/training.ipynb`](Notebooks/training.ipynb) on my laptop (CPU only, the data is small). Three models, tried in order of complexity and compared on the **validation** set:
 
1. **Ridge regression** (features scaled), with `alpha` tuned.
2. **Random Forest**, with `n_estimators`, `max_depth`, `min_samples_leaf` and `max_features` tuned one at a time.
3. **XGBoost**, with `learning_rate`, `max_depth` and `min_child_weight` tuned one at a time. The number of trees is picked by early stopping on the validation set.
 
Random Forest tuning curves (each line is one value of the setting, plotted against the number of trees):
 
<p align="center">
<img src="images/rf_max_depth.png" width="32%" alt="Random Forest max_depth">
<img src="images/rf_min_samples_leaf.png" width="32%" alt="Random Forest min_samples_leaf">
<img src="images/rf_max_features.png" width="32%" alt="Random Forest max_features">
</p>
 
XGBoost tuning curves (validation RMSE while boosting):
 
<p align="center">
<img src="images/xgb_learning_rate.png" width="32%" alt="XGBoost learning_rate">
<img src="images/xgb_max_depth.png" width="32%" alt="XGBoost max_depth">
<img src="images/xgb_min_child_weight.png" width="32%" alt="XGBoost min_child_weight">
</p>
 
All scores below are on the validation set.
 
| Model | MAE | RMSE | R² | Within ±200 |
|---|---|---|---|---|
| Baseline (always predict the average rating) | 602.8 | 722.5 | 0.00 | 20.2% |
| Ridge (alpha = 10) | 182.7 | 237.4 | 0.892 | 64.0% |
| Random Forest (tuned) | 147.7 | 207.9 | 0.917 | 75.2% |
| XGBoost (default settings) | 144.0 | 203.9 | 0.920 | 75.8% |
| **XGBoost (tuned)** | **141.2** | **196.3** | **0.926** | **76.5%** |
 
**Tuned settings**
 
- Ridge: `alpha = 10`. The score barely changes from 0.001 up to 10, only a very strong penalty (1000) makes it worse.
- Random Forest: `n_estimators = 180`, `max_depth = 30`, `min_samples_leaf = 2`, `max_features = 0.4`.
- XGBoost: `learning_rate = 0.1`, `max_depth = 5`, `min_child_weight = 1`, and about 310 trees (the best round on validation was 314, and it came out slightly lower when training on train + validation).
 
Ridge already removes about two thirds of the baseline error, because solve count has a straight-line link with rating. The tree models then pick up interactions a line cannot, such as the same solve count meaning different things at different positions in a contest. Tuning XGBoost helped a little (RMSE 203.9 to 196.3), so most of the quality comes from the features and the choice of model.
 
**Final model.** XGBoost with the settings above, retrained on train + validation (80% of the data) with a fixed 310 trees, then scored once on the test set.
 
## 6. Results
 
Test set (1,854 problems the model never saw during tuning):
 
| Metric | Value |
|---|---|
| MAE | **137.9** rating points |
| RMSE | **190.1** |
| R² | **0.931** |
| Within ±200 of the real rating | **76.8%** |
 
On new problems the model is off by about 138 rating points on average, compared with about 603 for always guessing the average. It explains about 93% of the variation in difficulty, and three out of four predictions land within two rating steps (±200). The test score is as good as the validation score (RMSE 190.1 against 196.3), so the model is not just fitting the validation set.
 
## 7. Limitations
 
- **Rating and solve count are related by design.** Codeforces ratings are partly calculated from how many people solve a problem. So this model estimates the rating of a problem from public statistics, it does not judge difficulty from the problem statement.
- **Solve count is a lifetime count.** The model was trained on counts from a snapshot of mature problems. A problem released yesterday has very few solves, and the data has nothing like that, so predictions are most reliable once a problem has had time to collect solves.
- **The data is about two years old** (contest ids up to 2010). `age` is counted from that contest, and the API treats anything newer as age 1.
- **Limited vocabulary.** Only the 37 tags and 27 index values seen in training are used. An unknown tag is ignored and a rare index becomes `other`.
- **Typical error is about 140 rating points.** Good enough to place a problem in the right band, not to tell 1700 from 1800.
- **The API trusts its input.** It does not reject impossible values (a negative solve count, for example), so send sensible numbers.
- **The model file is tied to library versions.** `model/model.bin` is a pickle made with scikit-learn 1.9.1 and XGBoost 3.2.0, which is why those versions are pinned.
 
## 8. Project layout and scripts
 
```
codeforces-problem-rating-predictor/
├── scripts/
│   ├── train.py                 # retrains the final model and saves model/model.bin
│   ├── predict.py               # FastAPI service
│   └── test.py                  # sends one example request to a running API
├── streamlit_app/
│   ├── app.py                   # Streamlit front end (calls the API)
│   └── requirements.txt
├── Notebooks/
│   └── training.ipynb           # cleaning, EDA, feature importance, model comparison, tuning
├── data/
│   ├── raw/cf-problems.csv      # original Kaggle file
│   └── processed/problems_processed.csv
├── model/
│   └── model.bin                # XGBoost + DictVectorizer + settings (pickle)
├── images/                      # pictures used in this README
├── Dockerfile
├── .dockerignore
├── requirements.txt             # local environment (notebook, training)
└── requirements-docker.txt      # small list for the container
```
 
| Script | What it does |
|---|---|
| `scripts/train.py` | Splits the data, trains the final XGBoost, prints the test scores and saves `model/model.bin` |
| `scripts/predict.py` | FastAPI app that loads `model.bin`, builds the features and answers `POST /predict` |
| `scripts/test.py` | Sends one example problem to the API on `localhost:9696` |
| `streamlit_app/app.py` | A form that sends the values to the API and shows the predicted rating |
 
## 9. Installation
 
You need Python 3.11.
 
```bash
git clone https://github.com/Mayurkshirsagar-web/codeforces-problem-rating-predictor.git
cd codeforces-problem-rating-predictor
 
python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux / macOS
source .venv/bin/activate
 
pip install -r requirements.txt
```
 
All versions are pinned in `requirements.txt` (scikit-learn 1.9.1, XGBoost 3.2.0, NumPy 2.4.6, pandas 3.1.2 and so on).
 
## 10. Reproducibility
 
- **Data:** both the raw CSV and the processed CSV are committed, so nothing has to be downloaded.
- **Seed:** 42 for the splits and for the models.
- **Versions:** pinned in `requirements.txt` and `requirements-docker.txt`.
- **Processed data:** `Notebooks/training.ipynb` rebuilds `data/processed/problems_processed.csv` from the raw file (run it from top to bottom, from inside the `Notebooks/` folder). You only need this if you change the cleaning.
- **Training script:** from any folder run
 
```bash
python scripts/train.py
```
 
It reads the processed CSV, makes the same test split as the notebook (20%, seed 42), trains XGBoost on the remaining 80% with the settings above (310 trees), prints the test scores and saves `model/model.bin`. It also reads the raw CSV once, to get the newest contest id used for `age`. It takes a few seconds on a laptop.
 
Expected output (rounded here, and the last digits can differ between machines):
 
```
MAX_CONTEST: 2010
Final Model Score: MAE 137.87, RMSE 190.07, R2 0.9306, within_200 0.768
```
 
The notebook reports 138.0 / 189.6 / 0.931 / 76.7%. It lets early stopping pick the tree count (305) using the test set, and the script uses a fixed 310 trees instead, so the script's numbers are the clean ones to quote.
 
- **Test set:** used once for the final model.
 
## 11. Running it locally
 
**The API**
 
```bash
python scripts/predict.py
```
 
It starts on <http://localhost:9696>. Open <http://localhost:9696/docs> for a page where you can try requests in the browser, or send one yourself:
 
```bash
curl -X POST http://localhost:9696/predict \
  -H "Content-Type: application/json" \
  -d '{"index": "C", "tags": ["combinatorics", "dp", "probabilities"], "solved_count": 1357, "contest_id": 28, "has_points": true}'
```
 
(On Windows use `python scripts/test.py` instead, it sends the same request, and avoids PowerShell quoting problems.)
 
Response (problem 28C has a real rating of 2200):
 
```json
{
  "predicted_rating": 2040.8,
  "rounded_to_100": 2000
}
```
 
How it works: `scripts/predict.py` loads `model/model.bin` once at startup. For every request it rebuilds the same features as in training: the index becomes `other` if it is rare, `log1p` is applied to the solve count, `age` is computed from the saved newest contest id, and every tag becomes a 0 or 1. Then it runs the encoder and the model.
 
**The Streamlit app**
 
```bash
pip install streamlit
# Windows PowerShell
$env:API_URL = "http://localhost:9696"
# Linux / macOS
export API_URL=http://localhost:9696
 
streamlit run streamlit_app/app.py
```
 
The app reads the API address from the `API_URL` setting (a Streamlit secret on the cloud, an environment variable locally) and falls back to `localhost:9696`. To use the Render API instead, set `API_URL` to its address.
 
## 12. Docker
 
The container only needs a small runtime (FastAPI, uvicorn, NumPy, scikit-learn and the CPU build of XGBoost), not Jupyter or the plotting libraries. It uses `requirements-docker.txt`.
 
```bash
docker build -t cf-rating-predictor .
docker run -it --rm -p 9696:9696 cf-rating-predictor
```
 
Then use the same requests as above on <http://localhost:9696/predict>. `-p 9696:9696` connects the port inside the container to your laptop.
 
Two details in the Dockerfile worth knowing: it installs `libgomp1` because XGBoost needs it and slim images do not have it, and it uses `xgboost-cpu`, a smaller build without the GPU libraries.
 
## 13. Cloud deployment
 
The API runs on [Render](https://render.com) as a Docker web service (free instance, built from this repo's `Dockerfile`). The Streamlit app runs on Streamlit Community Cloud and calls the API.
 
| | URL |
|---|---|
| Streamlit app | <https://codeforces-problem-rating-predictor-h63rjhdyxq5spbckpxemfj.streamlit.app/> |
| API (Render) | <https://codeforces-problem-rating-predictor.onrender.com> (docs at `/docs`) |
 
Both are free instances. They go to sleep when nobody uses them, so **the first request after a pause can take up to a minute**. Open the app once and wait, then it answers normally.
 
![Render deploy succeeded, service live](images/render-live.png)
 
![the live Streamlit app predicting 28C](images/streamlit-demo.png)
 
### Deploy the API on Render, step by step
 
1. Push the repo to GitHub.
2. On render.com choose New > Web Service and connect the repo.
3. Runtime: Docker (it uses the `Dockerfile` in the repo root). Instance type: Free.
4. Add the environment variable `PORT` = `9696`, so Render sends traffic to the port the app listens on.
5. Click Create Web Service. Render builds the image and gives you a URL.
6. Test it: open `<your-url>/docs`, or run `scripts/test.py` after changing the URL inside it.
 
Pushing to `main` redeploys it automatically.
 
### Deploy the Streamlit app, step by step
 
1. Make sure `streamlit_app/app.py` and `streamlit_app/requirements.txt` (just `streamlit` and `requests`) are pushed to GitHub.
2. Go to share.streamlit.io, sign in with GitHub and choose Create app.
3. Pick this repository, branch `main`, and main file path `streamlit_app/app.py`.
4. Under Advanced settings choose Python 3.11 and add this secret, with your own Render address:
   ```
   API_URL = "https://codeforces-problem-rating-predictor.onrender.com"
   ```
5. Click Deploy. You get a `streamlit.app` URL.
 
## 14. Credits
 
Course: this is a capstone project for [ML Zoomcamp](https://github.com/DataTalksClub/machine-learning-zoomcamp), a free course created by Alexey Grigorev and run by [DataTalks.Club](https://datatalks.club). My notes from the course are in [machine_learning_zoomcamp](https://github.com/Mayurkshirsagar-web/machine_learning_zoomcamp), and my first capstone is [vehicle-type-classifier-cnn](https://github.com/Mayurkshirsagar-web/vehicle-type-classifier-cnn).
 
Data: *Codeforces All Problems Dataset* by mdshoaibabdullahkhan on Kaggle, <https://www.kaggle.com/datasets/mdshoaibabdullahkhan/codeforces-all-problems-dataset>. The problems and ratings belong to [Codeforces](https://codeforces.com). This project is not affiliated with Codeforces. See the dataset page for its licence.
 
Tools: scikit-learn, XGBoost, FastAPI, Streamlit, Docker and Render.
 
