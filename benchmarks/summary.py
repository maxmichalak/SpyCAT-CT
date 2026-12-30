"""Display slice-level results from the archived confusion counts."""
import csv
from pathlib import Path


def main():
    with Path(__file__).with_name("results.csv").open(newline="", encoding="utf-8-sig") as file:
        print("Dataset      Method       Target    Sensitivity     FPR     Misses   False alarms")
        for row in csv.DictReader(file):
            tp, fn, fp, tn = (int(row[key]) for key in ("tp", "fn", "fp", "tn"))
            if tp + fn != fp + tn:
                raise ValueError(f"Unpaired observations in {row}")
            print(f"{row['dataset']:12} {row['method']:12} {row['validation_target']:8}"
                  f"{tp / (tp + fn):11.2%} {fp / (fp + tn):10.2%} {fn:10,} {fp:14,}")


if __name__ == "__main__":
    main()
