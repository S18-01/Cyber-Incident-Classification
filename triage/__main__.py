"""Command line.

  python -m triage train --train data/GUIDE_Train.csv --test data/GUIDE_Test.csv
  python -m triage train --train data/GUIDE_Train.csv --fraction 0.3      # less RAM: 30% of incidents
  python -m triage sample data/sample.csv                                  # synthetic file for a dry run
"""
import argparse
import sys

from . import sample, train


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="triage")
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--train", required=True)
    t.add_argument("--test")
    t.add_argument("--out", default="results")
    t.add_argument("--fraction", type=float, default=1.0, help="share of incidents to use (0-1), sampled by incident")
    t.add_argument("--nrows", type=int)
    s = sub.add_parser("sample")
    s.add_argument("path")
    s.add_argument("--incidents", type=int, default=1500)
    a = ap.parse_args(argv)
    if a.cmd == "train":
        r = train.run(a.train, a.test, a.out, a.fraction, a.nrows)
        best = max(r["models"], key=lambda m: m["macro_f1"])
        print(f"\nbest: {best['model']} macro-F1 {best['macro_f1']} on {r['eda']['incidents_test']:,} test incidents · results in {a.out}/")
        return 0
    sample.make(a.path, a.incidents)
    print(f"wrote synthetic sample to {a.path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
