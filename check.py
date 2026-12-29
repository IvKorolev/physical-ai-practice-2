"""Проверка итоговых метрик по журналам без GPU и внешних библиотек."""
from pathlib import Path
import csv
import json
from statistics import mean

data = Path(__file__).parent / "data"

def rows(name):
    with (data / name).open(encoding="utf-8", newline="") as src:
        return list(csv.DictReader(src))

scores = rows("results.csv")
episodes = rows("episodes.csv")
curves = rows("rewards.csv")
configs = json.loads((data / "configs.json").read_text(encoding="utf-8"))
assert len(scores) == len(configs) == 6 and len(episodes) == 60
for row in scores:
    key = row["experiment"]
    cfg = configs[key]["settings"]
    assert cfg["iterations"] == int(row["iterations"])
    assert cfg["envs"] == 4096 and cfg["seed"] == 1
    series = [r for r in curves if r["experiment"] == key]
    assert int(series[-1]["iteration"]) == cfg["iterations"] - 1
    assert float(series[-1]["mean_reward"]) == float(row["mean_reward"])
    group = [r for r in episodes if r["experiment"] == key]
    assert [int(r["seed"]) for r in group] == list(range(42, 52))
    for item in group:
        assert (float(item["distance"]) < 0.05) == (item["success"] == "True")
        assert (float(item["max_z"]) > 0.2) == (item["grasp"] == "True")
    successes = sum(r["success"] == "True" for r in group)
    assert successes == int(row["successes"]) == 10 * float(row["SR"])
    assert sum(r["grasp"] == "True" for r in group) == int(row["lifts"])
    assert round(mean(float(r["distance"]) for r in group)*100, 4) == float(row["mean_distance_cm"])
    assert round(float(row["mean_reward"]) - float(scores[0]["mean_reward"]), 2) == float(row["delta_reward"])
    assert 10 * (successes - int(scores[0]["successes"])) == int(row["delta_SR_pp"])
    print(f"{key:20}  SR {successes:2}/10    mean_reward {row['mean_reward']}")
