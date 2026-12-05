"""Condense measure_down.py runs without hiding non-bitwise candidates."""
import argparse
import csv
import json
from pathlib import Path
import sys


def rows(paths):
    for path in paths:
        result = json.loads(path.read_text())
        for case in result["cases"]:
            errors = case["mismatches"]
            yield dict(seed=result["seed"], splits=case["splits"], dynamic=case["dynamic"],
                       before_us=round(result["baseline_us"]["median_us"], 4),
                       candidate_us=round(case["us"]["median_us"], 4),
                       after_us=round(result["baseline_repeat_us"]["median_us"], 4),
                       comparisons=result["trials"] + result["layers"],
                       mismatched_outputs=len(errors),
                       mismatched_elements=sum(e["count"] for e in errors),
                       max_abs=max((e["max_abs"] for e in errors), default=0))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs="+")
    data = list(rows(parser.parse_args().runs))
    writer = csv.DictWriter(sys.stdout, fieldnames=data[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(data)
