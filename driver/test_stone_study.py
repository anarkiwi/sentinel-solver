"""Exercise archived and invalid search records."""

import json
from pathlib import Path

import pytest
from stoneburner import Ledger, exact_bundle

from driver import emu_suite, stone_study


@pytest.fixture
def study(tmp_path):
    source = Path(__file__).resolve().parents[1] / "docs/results/search.json"
    args = stone_study.options(
        [
            str(source),
            str(tmp_path / "trial"),
            str(tmp_path / "out"),
            "--boards",
            *map(str, emu_suite.SUITE),
            "--baseline",
            "a",
            "--candidate",
            "b",
            "--max-actions",
            "120",
            "--budget",
            "5",
            "--evaluator",
            "fixed",
        ]
    )
    return args, json.loads(source.read_text())


def test_tradeoff(study):
    args, rows = study
    rows["0"]["actions"] += 3
    rows["0"]["frames"] -= 5
    rows["42"]["won"] = False
    args.after.write_text(json.dumps(rows))
    result = exact_bundle(**stone_study.prepare(args))
    coords = {(r["group"], r["key"]): r for r in result["coordinates"]}
    assert coords["0", "actions"]["delta"] == -3
    assert coords["0", "frames"]["verdict"] == "gain"
    assert coords["42", "won"]["verdict"] == "loss"
    assert "delta" not in coords["42", "frames"]
    assert stone_study.plan_for(args)["units"] == list(
        map(str, sorted(emu_suite.SUITE))
    )


@pytest.mark.parametrize(
    "change",
    [
        {"won": "error"},
        {"won": 0},
        {"won": None, "actions": 121},
        {"won": False, "frames": -1},
        {"actions": 0},
        {"actions": 121},
        {"frames": None},
        {"enemies": 99},
        {"preset": "other"},
        {"digest": ""},
    ],
)
def test_invalid(study, change):
    args, rows = study
    rows["0"].update(change)
    args.after.write_text(json.dumps(rows))
    with pytest.raises(ValueError):
        stone_study.prepare(args)


def test_missing(study):
    args, rows = study
    del rows["42"]
    args.after.write_text(json.dumps(rows))
    with pytest.raises(ValueError, match="cover"):
        stone_study.prepare(args)


def test_error_is_not_a_win():
    with pytest.raises(ValueError, match="invalid outcome"):
        emu_suite.summary({"landscape": 0, "won": "error", "trace": []}, "wide")
    assert (
        emu_suite.summary({"landscape": 0, "won": False, "trace": []}, "wide")["won"]
        is False
    )


def test_plan_before_collection(study):
    args, rows = study
    args.scope = "confirmation"
    assert not args.after.exists()
    plan = stone_study.plan_for(args)
    assert plan["scope"] == "confirmation"
    assert plan["protocol"] == {
        "evaluator": "fixed",
        "adapter": "emu_suite-v3",
        "max_actions": 120,
        "stoneburner_exact_v1": {"won": "max", "frames": "min", "actions": "min"},
        "stoneburner_paired_v1": {"frames": "won", "actions": "won"},
        "stoneburner_censored_v1": True,
    }
    args.after.write_text(json.dumps(rows))
    assert plan == stone_study.prepare(args)["plan"]


def test_duplicate_landscape(study):
    args, _ = study
    args.boards.append(0)
    with pytest.raises(ValueError, match="duplicate"):
        stone_study.plan_for(args)


def test_duplicate_summary_key(study):
    args, _ = study
    args.after.write_text('{"0": {}, "0": {}}')
    with pytest.raises(ValueError, match="duplicate"):
        stone_study.prepare(args)


def test_locked_study(tmp_path, study):
    args, rows = study
    with Ledger(tmp_path / "study.sqlite") as ledger:
        for scope, board in (("development", "0"), ("confirmation", "42")):
            base = tmp_path / f"{scope}.base"
            trial = tmp_path / f"{scope}.trial"
            plan = tmp_path / f"{scope}.plan"
            output = tmp_path / scope
            options = [
                "--scope",
                scope,
                "--baseline",
                "base",
                "--candidate",
                "trial",
                "--boards",
                board,
                "--budget",
                "1",
                "--max-actions",
                str(args.max_actions),
                "--evaluator",
                "fixed",
            ]
            stone_study.main(
                [str(base), str(trial), str(plan), "--plan-only", *options]
            )
            if scope == "development":
                study_id = ledger.register(plan, "base")
            else:
                ledger.lock(study_id, "trial", "frames", plan)
            base.write_text(json.dumps({board: rows[board]}))
            rows[board]["frames"] -= 1
            trial.write_text(json.dumps({board: rows[board]}))
            stone_study.main([str(base), str(trial), str(output), *options])
            assert (output / "plan.json").read_bytes() == plan.read_bytes()
            if scope == "development":
                assert ledger.ingest(output)["decision"] == "nominate"
                details = ledger.explain(
                    study_id, "trial", coordinate=(board, "frames")
                )
                assert details["witnesses"] == {
                    "/native/before/0": json.loads(base.read_bytes())["0"],
                    "/native/after/0": json.loads(trial.read_bytes())["0"],
                }
            else:
                assert ledger.confirm(output)["outcome"] == "recommend"


@pytest.mark.parametrize("won, verdict", [(None, "untested"), (False, "neutral")])
def test_unavailable_costs(study, won, verdict):
    args, rows = study
    rows["0"].update(won=won, actions=None, frames=None)
    args.after.write_text(json.dumps(rows))
    result = exact_bundle(**stone_study.prepare(args))
    coords = {r["key"]: r for r in result["coordinates"] if r["group"] == "0"}
    assert coords["won"]["verdict"] == ("untested" if won is None else "loss")
    for key in ("actions", "frames"):
        assert coords[key]["verdict"] == verdict
        assert "delta" not in coords[key]


@pytest.mark.parametrize("key", ["won", "actions", "frames"])
def test_missing_field(study, key):
    args, rows = study
    del rows["0"][key]
    args.after.write_text(json.dumps(rows))
    with pytest.raises(ValueError, match="malformed"):
        stone_study.prepare(args)
