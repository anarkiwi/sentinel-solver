"""Pair archived emu_suite summaries for Stoneburner."""

import argparse
import json
import re
from pathlib import Path

from tqdm import tqdm


def _unique(pairs):
    record = dict(pairs)
    if len(record) != len(pairs):
        raise ValueError("duplicate summary key")
    return record


def _count(n):
    return isinstance(n, int) and not isinstance(n, bool) and n >= 0


def _read(path, boards, limit):
    rows = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_unique)
    if set(rows) != set(boards):
        raise ValueError(f"{path} does not cover the requested landscapes")
    for key, row in rows.items():
        if (
            str(row.get("landscape")) != key
            or not isinstance(row.get("won"), bool)
            or not all(
                _count(row.get(k))
                for k in ("landscape", "actions", "frames", "enemies")
            )
        ):
            raise ValueError(f"malformed result in {path} for landscape {key}")
        if (
            row["actions"] > limit
            or (row["won"] and not (row["actions"] and row["frames"]))
            or not re.fullmatch("[0-9a-f]{64}", row.get("digest", ""))
            or not row.get("preset")
        ):
            raise ValueError(f"invalid emu_suite result in {path} for landscape {key}")
    if len({row["preset"] for row in rows.values()}) != 1:
        raise ValueError("mixed presets in one arm")
    return rows


def _effects(before, after):
    yield "won", int(after["won"]) - int(before["won"])
    for metric in ("frames", "actions"):
        yield metric, (
            before[metric] - after[metric] if before["won"] and after["won"] else None
        )


def prepare(args):
    """Require identical cohorts and compare resource counts only on paired wins."""
    boards = [str(i) for i in sorted(args.boards)]
    if len(set(boards)) != len(boards) or args.max_actions <= 0:
        raise ValueError("duplicate landscape or invalid action budget")
    base = _read(args.before, boards, args.max_actions)
    trial = _read(args.after, boards, args.max_actions)
    metrics, results = [], []
    for key in tqdm(boards, unit="board", desc="pairing"):
        if base[key]["enemies"] != trial[key]["enemies"]:
            raise ValueError(f"enemy count differs on landscape {key}")
        for name, delta in _effects(base[key], trial[key]):
            metric = {"group": key, "key": name, "role": "required"}
            metrics.append(metric)
            row = dict(metric, verdict="neutral")
            if delta is not None:
                row.update(
                    delta=delta,
                    verdict="gain" if delta > 0 else "loss" if delta < 0 else "neutral",
                )
            results.append(row)
    protocol = {
        "evaluator": args.evaluator,
        "adapter": "emu_suite-v1",
        "max_actions": args.max_actions,
        "test": "exact",
        "costs": "paired wins only",
    }
    plan = {
        "project": "sentinel-solver",
        "scope": args.scope,
        "protocol": protocol,
        "units": boards,
        "coordinates": metrics,
        "gates": ["paired_suite"],
        "budget": args.budget,
    }
    return {
        "directory": args.out,
        "plan": plan,
        "baseline": args.baseline,
        "candidate": args.candidate,
        "coordinates": results,
        "gates": [{"key": "paired_suite", "verdict": "pass"}],
        "evidence": {"before": base, "after": trial},
    }


def options(argv):

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--baseline", required=True)
    parser.add_argument("--candidate", required=True)
    parser.add_argument("--evaluator", required=True)
    parser.add_argument("--boards", nargs="+", required=True, type=int)
    parser.add_argument("--max-actions", required=True, type=int)
    parser.add_argument("--budget", required=True, type=int)
    parser.add_argument(
        "--scope", choices=["development", "confirmation"], default="development"
    )
    return parser.parse_args(argv)


def main(argv=None):
    from stoneburner import bundle

    bundle(**prepare(options(argv)))


if __name__ == "__main__":
    main()
