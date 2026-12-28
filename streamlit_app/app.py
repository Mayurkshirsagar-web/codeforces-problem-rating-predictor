import os

import requests
import streamlit as st

# API address: Streamlit secret on the cloud, env variable / localhost when running locally
try:
    API_URL = st.secrets["API_URL"]
except Exception:
    API_URL = os.getenv("API_URL", "http://localhost:9696")

TAGS = ['*special', '2-sat', 'binary search', 'bitmasks', 'brute force', 'chinese remainder theorem',
        'combinatorics', 'constructive algorithms', 'data structures', 'dfs and similar',
        'divide and conquer', 'dp', 'dsu', 'expression parsing', 'fft', 'flows', 'games', 'geometry',
        'graph matchings', 'graphs', 'greedy', 'hashing', 'implementation', 'interactive', 'math',
        'matrices', 'meet-in-the-middle', 'number theory', 'probabilities', 'schedules',
        'shortest paths', 'sortings', 'string suffix structures', 'strings', 'ternary search',
        'trees', 'two pointers']
INDEXES = ['A', 'A1', 'A2', 'B', 'B1', 'B2', 'C', 'C1', 'C2', 'D', 'D1', 'D2', 'E', 'E1', 'E2',
           'F', 'F1', 'F2', 'G', 'G1', 'G2', 'H', 'I', 'J', 'K', 'L', 'M']

st.set_page_config(page_title="Codeforces Rating Predictor", page_icon="🎯")
st.title("Codeforces problem rating predictor")
st.write("Estimates a problem's difficulty rating from its tags, position in the contest, "
         "solve count and contest age.")

with st.form("problem"):
    col1, col2 = st.columns(2)
    index = col1.selectbox("Problem index", INDEXES, index=INDEXES.index("D"))
    contest_id = col2.number_input("Contest ID", min_value=1, value=1950, step=1)
    solved_count = col1.number_input("Solved count (problemset page)", min_value=0, value=3000, step=100)
    has_points = col2.checkbox("Problem has points (old-style scoring)")
    tags = st.multiselect("Tags", TAGS, default=["dp"])
    submitted = st.form_submit_button("Predict rating")

if submitted:
    payload = {
        "index": index,
        "tags": tags,
        "solved_count": int(solved_count),
        "contest_id": int(contest_id),
        "has_points": has_points,
    }
    try:
        with st.spinner("Asking the API (the free server can take up to a minute to wake up)..."):
            r = requests.post(f"{API_URL}/predict", json=payload, timeout=90)
        r.raise_for_status()
        result = r.json()
        st.metric("Predicted rating", result["rounded_to_100"])
        st.caption(f"Raw model output: {result['predicted_rating']}")
    except requests.RequestException as e:
        st.error(f"Could not get a prediction from the API: {e}")

st.divider()
st.caption("Solved count is the lifetime count, so a problem that was just released and has few "
           "solves yet is outside what the model was trained on. Typical error: about 140 rating points.")