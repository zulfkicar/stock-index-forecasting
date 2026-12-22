"""Read standalone, unmodified daily index levels for the saved study."""
import csv
from datetime import date
from hashlib import sha256
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd

START, END = "2017-01-01", "2024-12-31"
SESSIONS = "3ae7361fc017dabd35622ced949b02622d96bc0c85ed586e37de583e97de0a26"
CLOSES = {
    "KSE100": "80dea4d7b6f3450d2367ff5b43baaf039b712966a5b1c5708d04e1d77a1d0e84",
    "KMI30": "84f000a2738f42bd0568b196b0da7d2e711a6c9d4e9cd1a9ea5373d4e2aaf9b4",
}


def records(path, code):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        if path.suffix == ".json":
            for row in json.load(stream)["data"]:
                yield row["fdate"], re.sub("<[^>]+>", "", row["sIndex"]), row["sClose"]
        else:
            reader = csv.DictReader(stream, strict=True)
            fields = [s.strip().lower() for s in reader.fieldnames or []]
            if sorted(fields) not in (["close", "date"], ["close", "date", "index"]):
                raise ValueError(f"{code}: expected Date,Close and optional Index")
            reader.fieldnames = fields
            for row in reader:
                if None in row:
                    raise ValueError(f"{code}: extra field; quote grouped numbers")
                yield row["date"], row.get("index", code), row["close"]


def clean(rows, code):
    levels = {}
    for number, (day, symbol, close) in enumerate(rows, 1):
        day = str(day).strip()
        if not re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}", day):
            raise ValueError(f"{code}: expected ISO date at record {number}")
        date.fromisoformat(day)
        if not START <= day <= END:
            continue
        if str(symbol).strip().upper() != code:
            raise ValueError(f"{code}: wrong index on {day}")
        raw = str(close).strip()
        if not re.fullmatch(r"(?:[0-9]+|[0-9]{1,3}(?:,[0-9]{3})+)(?:\.[0-9]+)?", raw):
            raise ValueError(f"{code}: invalid close on {day}")
        value = float(raw.replace(",", ""))
        if not np.isfinite(value) or value <= 0:
            raise ValueError(f"{code}: expected finite positive close on {day}")
        if day in levels and levels[day] != value:
            raise ValueError(f"{code}: conflicting closes on {day}")
        levels[day] = value
    return pd.Series(levels, dtype=float, name=code).sort_index()


def history(directory):
    panel = {}
    for code in CLOSES:
        paths = [Path(directory) / (code + suffix) for suffix in (".csv", ".json")]
        found = [p for p in paths if p.is_file()]
        if len(found) != 1:
            raise ValueError(f"Supply exactly one of {code}.csv and {code}.json")
        panel[code] = clean(records(found[0], code), code)
    left, right = panel.values()
    if not left.index.equals(right.index):
        diff = left.index.symmetric_difference(right.index)
        raise ValueError(f"Unpaired sessions: {len(diff)}, first {diff.min()}")
    # Check the shared grid too: an inner join cannot detect two identical gaps.
    if sha256("".join(left.index).encode()).hexdigest() != SESSIONS:
        raise ValueError("Session dates differ from the 1,980 saved sessions")
    for code, series in panel.items():
        if sha256(series.to_numpy(dtype="<f8").tobytes()).hexdigest() != CLOSES[code]:
            raise ValueError(f"{code}: closes differ from the saved study; check series and revisions")
    levels = pd.DataFrame(panel)
    levels.index = pd.to_datetime(levels.index).as_unit("ns")
    return levels
