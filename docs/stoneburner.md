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

## Register and confirm

In Bash, set the three IDs as above and create the plan files before
running either arm. The first two paths can be absent with `--plan-only`.
The last path then names a new file. Registration returns a JSON string.

```bash
mkdir -p out/logs
common=(--baseline "$BASE_ID" --candidate "$TRIAL_ID" --evaluator "$EVALUATOR_ID" --max-actions 120)
dev=(--boards 0 42 60 --budget 10)
check=(--scope confirmation --boards 110 298 321 --budget 1)
db=out/logs/studies.sqlite
python -m driver.stone_study out/base.json out/trial.json out/logs/dev.json "${common[@]}" "${dev[@]}" --plan-only
study=$(stoneburner --db "$db" register out/logs/dev.json "$BASE_ID" | jq -er .)
# Run each development arm on boards 0 42 60 into its respective summary.
python -m driver.stone_study out/base.json out/trial.json out/logs/dev "${common[@]}" "${dev[@]}"
stoneburner --db "$db" import out/logs/dev
stoneburner --db "$db" show "$study"
```

Continue only for a nominated arm with a frames gain. Choose independent
unused landscapes in place of the sample confirmation boards.

```bash
python -m driver.stone_study out/a.json out/b.json out/logs/check.json "${common[@]}" "${check[@]}" --plan-only
stoneburner --db "$db" lock "$study" "$TRIAL_ID" frames out/logs/check.json
# Run both locked arms on the confirmation boards into a.json and b.json.
python -m driver.stone_study out/a.json out/b.json out/logs/check "${common[@]}" "${check[@]}"
stoneburner --db "$db" confirm out/logs/check
```
