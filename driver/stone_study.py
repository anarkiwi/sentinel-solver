"""Pair archived emu_suite summaries for Stoneburner."""

import argparse
import re
from pathlib import Path

from stoneburner import exact_bundle
from stoneburner.contract import decode, encode
from stoneburner.exact import CENSORED, PAIRED, PROTOCOL
from tqdm import tqdm

DIRECTIONS = {"won": "max", "frames": "min", "actions": "min"}


def _count(n):
    return isinstance(n, int) and not isinstance(n, bool) and n >= 0


def _valid_measurements(row):
    return (
        DIRECTIONS.keys() <= row.keys()
        and isinstance(row["won"], bool | None)
        and all(row[k] is None or _count(row[k]) for k in ("actions", "frames"))
    )


def _read(path, boards, limit):
    rows = decode(path.read_bytes())
    if not isinstance(rows, dict) or set(rows) != set(boards):
        raise ValueError(f"{path} does not cover the requested landscapes")
    for key, row in rows.items():
        if (
            not isinstance(row, dict)
            or str(row.get("landscape")) != key
            or not _count(row.get("landscape"))
            or not _count(row.get("enemies"))
            or not _valid_measurements(row)
        ):
            raise ValueError(f"malformed result in {path} for landscape {key}")
        if (row["actions"] or 0) > limit or (
            row["won"] and not (row["actions"] and row["frames"])
        ):
            raise ValueError(f"invalid costs in {path} for landscape {key}")
        if (
            not isinstance(row.get("digest"), str)
            or not re.fullmatch("[0-9a-f]{64}", row.get("digest", ""))
            or not isinstance(row.get("preset"), str)
            or not row["preset"].strip()
        ):
            raise ValueError(f"invalid emu_suite result in {path} for landscape {key}")
    if len({row["preset"] for row in rows.values()}) != 1:
        raise ValueError("mixed presets in one arm")
    return rows


def plan_for(args):
    """Freeze the board list and costs without opening either arm."""
    boards = [str(i) for i in sorted(args.boards)]
    if (
        len(set(boards)) != len(boards)
        or args.max_actions <= 0
        or args.budget <= 0
        or min(args.boards) < 0
    ):
        raise ValueError("duplicate landscape or invalid action budget")
    metrics = [
        {"group": board, "key": metric, "role": "required"}
        for board in boards
        for metric in DIRECTIONS
    ]
    protocol = {
        "evaluator": args.evaluator,
        "adapter": "emu_suite-v3",
        "max_actions": args.max_actions,
        PROTOCOL: DIRECTIONS,
        CENSORED: True,
        PAIRED: {"frames": "won", "actions": "won"},
    }
    return {
        "project": "sentinel-solver",
        "scope": args.scope,
        "protocol": protocol,
        "units": boards,
        "coordinates": metrics,
        "gates": ["paired_suite"],
        "budget": args.budget,
    }


def prepare(args):
    """Require identical cohorts and compare resource counts only on paired wins."""
    plan = plan_for(args)
    base = _read(args.before, plan["units"], args.max_actions)
    trial = _read(args.after, plan["units"], args.max_actions)
    measurements = {}
    for key in tqdm(plan["units"], unit="board", desc="pairing"):
        before, after = base[key], trial[key]
        if before["enemies"] != after["enemies"]:
            raise ValueError(f"enemy count differs on landscape {key}")
        measurements[key] = {
            name: [
                None if row[name] is None else int(row[name]) for row in (before, after)
            ]
            for name in DIRECTIONS
        }
    return {
        "directory": args.out,
        "plan": plan,
        "baseline": args.baseline,
        "candidate": args.candidate,
        "measurements": measurements,
        "witnesses": {
            (board, name): [f"/native/before/{board}", f"/native/after/{board}"]
            for board in plan["units"]
            for name in DIRECTIONS
        },
        "gates": [{"key": "paired_suite", "verdict": "pass"}],
        "evidence": {"before": base, "after": trial},
    }


def options(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--plan-only",
        action="store_true",
        help="write the plan to OUT without reading the summaries",
    )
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
    args = options(argv)
    if args.plan_only:
        data = encode(plan_for(args))
        with args.out.open("xb") as stream:
            stream.write(data)
    else:
        exact_bundle(**prepare(args))


if __name__ == "__main__":
    main()
