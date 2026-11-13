"""SpaceNet 8 road prioritization experiment."""
import argparse
from pathlib import Path

from dataset import overlays, prepare


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["overlays", "prepare", "evaluate", "demo", "all"])
    parser.add_argument("--data", type=Path, default=Path("data/Germany"))
    parser.add_argument("--work", type=Path, default=Path("work"))
    parser.add_argument("--output", type=Path, default=Path("results"))
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")
    if args.stage in ("overlays", "all"):
        overlays(args.data, args.output / "overlays")
    if args.stage in ("prepare", "all"):
        prepare(args.data, args.work)
    if args.stage in ("evaluate", "all"):
        from benchmark import benchmark
        benchmark(args.work, args.output, args.threads)
    if args.stage in ("demo", "all"):
        from export_demo import export
        export(args.data, args.work, args.output)


if __name__ == "__main__":
    main()
