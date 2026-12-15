"""Command line interface.

    python -m bd_crime train   [--data CSV]
    python -m bd_crime predict --json '{"incident_month": 7, ...}'
    python -m bd_crime predict --json-file incident.json
    python -m bd_crime predict --csv incidents.csv [--out predictions.csv]
    python -m bd_crime features          # list the input features
    python -m bd_crime example           # print one example input as JSON

Add --allow-missing to predict with some features absent (they are treated
as missing values, which lowers reliability).
"""

from __future__ import annotations

import argparse
import json
import sys

import pandas as pd


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m bd_crime", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)

    t = sub.add_parser("train", help="train, evaluate and save the model")
    t.add_argument("--data", help="path to the raw CSV (default: data/bd_crime_sample.csv)")
    t.add_argument("--no-plots", action="store_true")

    p = sub.add_parser("predict", help="predict crime type")
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--json", help="one incident as a JSON object")
    src.add_argument("--json-file", help="file with a JSON object or a list of objects")
    src.add_argument("--csv", help="CSV file with one incident per row")
    p.add_argument("--out", help="write CSV predictions here (with --csv)")
    p.add_argument("--allow-missing", action="store_true")

    sub.add_parser("features", help="list the input features")
    sub.add_parser("example", help="print one example input row as JSON")

    args = parser.parse_args(argv)

    if args.cmd == "train":
        from .schema import DEFAULT_DATA
        from .train import train_and_evaluate
        train_and_evaluate(args.data or DEFAULT_DATA, make_plots=not args.no_plots)
        return 0

    if args.cmd == "features":
        from .schema import FEATURE_DESCRIPTIONS, FEATURES
        for f in FEATURES:
            print(f"{f:24s} {FEATURE_DESCRIPTIONS[f]}")
        return 0

    if args.cmd == "example":
        from .data import load_raw
        from .schema import FEATURES
        row = load_raw().iloc[0][FEATURES].to_dict()
        print(json.dumps({k: (v.item() if hasattr(v, "item") else v) for k, v in row.items()}, indent=2))
        return 0

    from .predict import CrimePredictor
    predictor = CrimePredictor.load()
    try:
        if args.csv:
            result = predictor.predict_batch(pd.read_csv(args.csv), allow_missing=args.allow_missing)
            if args.out:
                result.to_csv(args.out, index=False)
                print(f"Wrote {len(result)} predictions to {args.out}")
            else:
                print(result.to_csv(index=False), end="")
            return 0
        payload = json.loads(args.json) if args.json else json.load(open(args.json_file))
        if isinstance(payload, list):
            result = predictor.predict_batch(payload, allow_missing=args.allow_missing)
            print(result.to_json(orient="records", indent=2))
        else:
            print(json.dumps(predictor.predict_one(payload, allow_missing=args.allow_missing), indent=2))
        return 0
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
