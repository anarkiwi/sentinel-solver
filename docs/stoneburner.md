# Stoneburner paired studies

Install Stoneburner from its checkout in the solver environment. Run
`python -m driver.emu_suite --out out/base.json` and repeat for the challenger
as `out/trial.json`. Use identical landscape lists, emulator and ROM versions,
action limits and evaluator settings. Record the implementation revision and all
effective search knobs in each arm ID.

```sh
python -m driver.stone_study out/base.json out/trial.json out/logs/pair \
    --baseline "$BASE_ID" --candidate "$TRIAL_ID" --evaluator "$EVALUATOR_ID" \
    --boards 0 42 60 110 298 321 335 373 1442 9716 9795 9950 \
    --max-actions 120 --budget 10
```

Import the resulting directory into Stoneburner. The budget counts comparison
attempts. Freeze these arguments before collection. Archived summaries omit
build and limit metadata, so evaluator identity and action limits are operator
attestations. Use archives only for exploration. For confirmation, run both
arms afresh on disjoint boards with `--scope confirmation` and unchanged IDs.

Each landscape votes independently on winning. Fewer actions and fewer
emulated frames are separate objectives on paired wins. Otherwise those
coordinates are neutral without numeric deltas. A win cannot offset a lost
board. A shorter game that takes more moves remains available for repair.
Compare native logs using `python -m driver.compare_runs` to locate the first
divergence. Wall time, energy and trace hashes remain evidence. The paired
suite gate checks summary consistency and cannot certify live VICE replay.
