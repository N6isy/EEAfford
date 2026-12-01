#!/usr/bin/env python3
"""Verify user-supplied upstream points and materialize EEAfford manifests."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package-root", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument(
        "--upstream-points",
        type=Path,
        required=True,
        help="Directory containing 3d_affordancenet/ and partnet_mobility/ point arrays.",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--verify-only", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    package = args.package_root.resolve()
    upstream = args.upstream_points.resolve()
    output = args.output.resolve()

    with (package / "data/point_fingerprints.csv").open(
        newline="", encoding="utf-8"
    ) as handle:
        expected = list(csv.DictReader(handle))

    errors: list[str] = []
    verified: dict[tuple[str, str], Path] = {}
    for row in expected:
        path = upstream / row["source_dataset"] / row["file_name"]
        key = (row["source_dataset"], row["source_asset_id"])
        if not path.is_file():
            errors.append(f"missing point array: {path}")
            continue
        array = np.load(path, allow_pickle=False)
        if array.shape != (2048, 3) or array.dtype != np.float32:
            errors.append(
                f"bad point representation: {path} shape={array.shape} dtype={array.dtype}"
            )
            continue
        actual = sha256(path)
        if actual != row["sha256"]:
            errors.append(
                f"point-order checksum mismatch: {path} expected={row['sha256']} actual={actual}"
            )
            continue
        verified[key] = path

    if errors:
        print(json.dumps({"status": "failed", "errors": errors[:100]}, indent=2))
        return 2
    if args.verify_only:
        print(json.dumps({"status": "verified", "assets": len(verified)}, indent=2))
        return 0

    output.mkdir(parents=True, exist_ok=True)
    for split in ("train", "validation", "final"):
        source = package / f"data/manifests/{split}.jsonl"
        target = output / f"{split}.jsonl"
        with source.open(encoding="utf-8") as reader, target.open(
            "w", encoding="utf-8"
        ) as writer:
            for line in reader:
                row = json.loads(line)
                key = (row["source_dataset"], row["source_asset_id"])
                row["point_cloud_path"] = str(verified[key])
                row["multi_channel_mask_path"] = str(
                    (package / row["multi_channel_mask_path"]).resolve()
                )
                writer.write(json.dumps(row, separators=(",", ":")) + "\n")

    print(
        json.dumps(
            {
                "status": "materialized",
                "assets": len(verified),
                "output": str(output),
                "splits": ["train.jsonl", "validation.jsonl", "final.jsonl"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
