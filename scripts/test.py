import requests

url = "http://localhost:9696/predict"

problem = {
    "index": "C",
    "tags": ["combinatorics", "dp", "probabilities"],
    "solved_count": 1357,
    "contest_id": 28,
    "has_points": True,
}

r = requests.post(url, json=problem)
print(r.status_code)
print(r.json())