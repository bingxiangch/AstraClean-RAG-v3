
import argparse
import json
from pathlib import Path

import pandas as pd


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("folder", type=Path)
    parser.add_argument("--dirty", required=True)
    parser.add_argument("--clean", required=True)

    args = parser.parse_args()
    folder = args.folder

    dirty = pd.read_csv(
        args.dirty, dtype=str, keep_default_na=False
    )

    clean = pd.read_csv(
        args.clean, dtype=str, keep_default_na=False
    )

    with open(folder / "split.json") as f:
        split = json.load(f)

    with open(folder / "columns.json") as f:
        columns = json.load(f)

    assert len(dirty) == len(clean)

    test_rows = set(split["test_row_numbers"])

    knowledge_rows = [
        i for i in range(len(dirty))
        if i not in test_rows
    ]

    d = dirty.iloc[knowledge_rows]
    c = clean.iloc[knowledge_rows]

    print(f"\nDataset: {folder.name}")
    print(f"Total rows: {len(dirty)}")
    print(f"Knowledge rows: {len(knowledge_rows)}")
    print(f"Test rows: {len(test_rows)}")

    results = []

    for attr in columns:
        mask = d[attr] != c[attr]

        available = int(mask.sum())

        pairs = pd.DataFrame({
            "dirty": d.loc[mask, attr],
            "clean": c.loc[mask, attr]
        })

        unique_pairs = len(pairs.drop_duplicates())

        results.append({
            "attribute": attr,
            "available_cases": available,
            "unique_pairs": unique_pairs
        })

    result = pd.DataFrame(results)

    print("\nAvailable historical corrections:")
    print(result.to_string(index=False))


if __name__ == "__main__":
    main()
