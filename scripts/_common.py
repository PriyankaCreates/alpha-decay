import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
RESULTS = ROOT / "results"
FIGS = ROOT / "figures"


def save_table(df, name, floatfmt=".2f"):
    p = RESULTS / f"{name}.md"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(df.to_markdown(floatfmt=floatfmt) + "\n")
    df.round(6).to_csv(RESULTS / f"{name}.csv")
    return df


def save_json(obj, name):
    p = RESULTS / f"{name}.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, indent=2, default=float))
