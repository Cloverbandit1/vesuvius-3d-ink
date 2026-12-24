"""Append one plain-English milestone to outputs/solving_feed.jsonl (for the contest dashboard)."""
import json, sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

FEED = Path(__file__).resolve().parents[1] / "outputs" / "solving_feed.jsonl"


def feed(stage: str, title: str, detail: str) -> None:
    FEED.parent.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(ZoneInfo("America/New_York")).strftime("%a %b %d, %Y %I:%M %p ET")
    with open(FEED, "a", encoding="utf-8") as f:
        f.write(json.dumps({"ts_et": ts, "stage": stage, "title": title, "detail": detail}, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    feed(sys.argv[1], sys.argv[2], sys.argv[3])
