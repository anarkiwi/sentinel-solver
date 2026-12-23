# Stoneburner paired studies

If upgrading from the GitHub archive, run `python -m pip uninstall stoneburner`
first. Both distributions install the same Python package and command.

Install the pinned [pystoneburner release](https://pypi.org/project/pystoneburner/)
with `python -m pip install -r requirements.txt` on Python 3.12 or newer.
The Python import and CLI are both `stoneburner`. Use a local SQLite
file per project. Record the implementation revision and all effective search
knobs in each arm ID. Use identical landscape lists, emulator and ROM versions,
action limits and evaluator settings.

The budget counts comparison
attempts. Freeze these arguments before collection. Archived summaries omit
build and limit metadata, so evaluator identity and action limits are operator
attestations. Use archives only for exploration. For confirmation, run both
arms afresh on disjoint boards with `--scope confirmation` and unchanged IDs.

Register a fresh study for the v3 adapter with pystoneburner 0.2.0.
Each board must include `won`, `actions` and `frames`. An explicit JSON
`null` for an unknown outcome makes all three comparisons untested.
A known loss uses `false`. Costs may be `null` on either a lost or an
unknown board. Wins require positive counts. Missing boards, omitted
fields and emulator errors remain invalid.

The adapter sends observed counts unchanged to Stoneburner. The ledger recomputes
each verdict and requires identical baseline win, frame and action counts
across candidates, including costs on unsuccessful boards. Register a new
study for changed settings or data. Each landscape votes independently on winning. Fewer actions and fewer
emulated frames are separate objectives on paired wins. For known outcomes without paired wins those
coordinates are neutral without numeric deltas. A win cannot offset a lost
board. A shorter game that takes more moves remains available for repair.
Compare native logs using `python -m driver.compare_runs` to locate the first
divergence. Wall time, energy and trace hashes remain evidence. The paired
suite gate checks summary consistency and cannot certify live VICE replay.

## Register and confirm

In Bash, create the plan files before
running either arm. The first two paths can be absent with `--plan-only`.
The last path then names a new file. Registration returns a JSON string.

```bash
mkdir -p out/logs
revision=$(git rev-parse HEAD)
BASE_ID="$revision-wide"
TRIAL_ID="$revision-narrow"
EVALUATOR_ID="csdb233853-moses-$(python -c 'from importlib.metadata import version; print(version("vagrant-moses"))')"
common=(--baseline "$BASE_ID" --candidate "$TRIAL_ID" --evaluator "$EVALUATOR_ID" --max-actions 120)
dev=(--boards 0 42 60 --budget 10)
check=(--scope confirmation --boards 110 298 321 --budget 1)
db=out/logs/studies.sqlite
python -m driver.stone_study out/base.json out/trial.json out/logs/dev.json "${common[@]}" "${dev[@]}" --plan-only
study=$(stoneburner --db "$db" register out/logs/dev.json "$BASE_ID" | jq -er .)
python -m driver.emu_suite 0 42 60 --preset wide --out-dir out/logs/base --out out/base.json
python -m driver.emu_suite 0 42 60 --preset narrow --out-dir out/logs/trial --out out/trial.json
python -m driver.stone_study out/base.json out/trial.json out/logs/dev "${common[@]}" "${dev[@]}"
stoneburner --db "$db" import out/logs/dev
stoneburner --db "$db" show "$study"
stoneburner --db "$db" explain "$study" "$TRIAL_ID" --coordinate 0 frames
```

Continue only for a nominated arm with a frames gain. Choose independent
unused landscapes in place of the sample confirmation boards.

```bash
python -m driver.stone_study out/a.json out/b.json out/logs/check.json "${common[@]}" "${check[@]}" --plan-only
stoneburner --db "$db" lock "$study" "$TRIAL_ID" frames out/logs/check.json
python -m driver.emu_suite 110 298 321 --preset wide --out-dir out/logs/a --out out/a.json
python -m driver.emu_suite 110 298 321 --preset narrow --out-dir out/logs/b --out out/b.json
python -m driver.stone_study out/a.json out/b.json out/logs/check "${common[@]}" "${check[@]}"
stoneburner --db "$db" confirm out/logs/check
```
