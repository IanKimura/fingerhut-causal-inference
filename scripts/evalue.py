"""Reproduce the supplementary E-019 point risk ratio and E-value from E-018."""
import argparse
from decimal import Decimal, localcontext
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("point_estimates", type=Path)
    args = parser.parse_args()
    treated, untreated, _ = json.loads(args.point_estimates.read_text(), parse_float=Decimal)["M1"]
    with localcontext() as context:
        context.prec = 40
        ratio = treated / untreated
        if ratio < 1:
            raise ValueError("This calculation expects the above-null E-018 risk ratio")
        evalue = ratio + (ratio * (ratio - 1)).sqrt()
        print(f"Treated-population risk ratio: {ratio:.12f}")
        print(f"Point E-value: {evalue:.12f}")


if __name__ == "__main__":
    main()
