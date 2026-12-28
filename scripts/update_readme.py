"""Write the auto-updated block of the README (between the markers) from the
latest results. Run after run_stocks.py and make_headline.py."""
from __future__ import annotations

import datetime as dt
import json
import re

from _common import RESULTS, ROOT

START, END = "<!-- latest:start -->", "<!-- latest:end -->"
MARKETS = [("india", "India (NIFTY 500)"), ("us_stocks", "US (large caps)")]
ROWS = ["Momentum 12-1", "Ridge", "Gradient boosting", "Gradient boosting, 3m smoothed"]


def block() -> str:
    data = {m: json.loads((RESULTS / m / "key_numbers.json").read_text()) for m, _ in MARKETS}
    today = dt.date.today().isoformat()
    through = max(d.get("prices_through", d["end"]) for d in data.values())
    lines = [
        START,
        f"**Last refreshed {today}** (prices through {through}). The chart and this table update "
        "weekly via GitHub Actions; the strategy itself still rebalances monthly, so numbers move "
        "when a month completes.",
        "",
        "| Out of sample, after costs: net Sharpe | " + " | ".join(lbl for _, lbl in MARKETS) + " |",
        "|---|" + "---:|" * len(MARKETS),
    ]
    for row in ROWS:
        vals = [f"{data[m]['ml'][row]['net_sharpe']:.2f}" if row in data[m]["ml"] else "" for m, _ in MARKETS]
        lines.append(f"| {row} | " + " | ".join(vals) + " |")
    lines.append("| Months out of sample | " + " | ".join(
        f"{data[m]['oos_start']} to {data[m]['end']}" for m, _ in MARKETS) + " |")
    lines.append(END)
    return "\n".join(lines)


def main():
    p = ROOT / "README.md"
    text = p.read_text()
    new = block()
    if START in text:
        text = re.sub(re.escape(START) + r".*?" + re.escape(END), lambda _: new, text, flags=re.S)
    else:
        text = text.replace("## Headline findings", new + "\n\n## Headline findings", 1)
    badge_date = dt.date.today().isoformat().replace("-", "--")
    text = re.sub(r"https://img\.shields\.io/badge/last%20refreshed-[0-9-]+-blue",
                  f"https://img.shields.io/badge/last%20refreshed-{badge_date}-blue", text)
    p.write_text(text)
    print("README updated")


if __name__ == "__main__":
    main()
