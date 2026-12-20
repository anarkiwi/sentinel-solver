# The search player

`driver/search_player.py` plays the real game. It plans on the ROM itself, running
cycle-exact on vagrant-moses, so a candidate's outcome is the game's own: there is no model
of time, of the enemies or of a move's effect to get wrong.

```bash
python -m driver.play_player 335 --emu          # open loop on the emulator
python -m driver.play_player 335                # live in VICE, recording an AVI
python -m driver.play_player 335 --preset narrow --width 8 --commit 2
```

`--preset` picks the knobs and `--width/--depth/--branch/--commit` override them one by one:

| preset | width | depth | branch | commit |
|---|---|---|---|---|
| `wide` (default) | 16 | 30 | 3 | 10 |
| `narrow` | 4 | 12 | 2 | 1 |

## How it plans

A receding-horizon beam over machine states (`SearchPlayer.run`). From the current machine it
searches `depth` plies, or until a child wins, then plays the first `commit` moves of the best
line and searches again from where they leave it.

| part | what it is |
|---|---|
| moves | `moves.views` over `moves.Board`: every candidate of every parent, each with the frame-cheapest keyboard view of its tile ([view selection](architecture.md#view-selection-viewspy)); `moves.action_views` re-aims each later action of a hop at the stack its creates leave |
| expansion | each move one `kbd_prog.compile_move` program, priced first by `moves.best_case`: an upper bound on its objective keys (the eye follows from the move, hyperspace lands no higher than `player_z + 1`, a drain only lowers energy). Children are forked best bound first, one `prog.forks` (`run_forks`, `keep=True`) per parent per round, until `width` distinct survivors beat every unforked bound; what is left could not be kept, so the beam is the one forking every child gives (`check=True` forks every child and records any outcome above its bound) |
| selection | `moves.keep_best(width)` under `moves.lexicographic`, ties to fewer frames; identity is the machine state (`machine_key`: RAM digest, cycle, registers, monitor state), so transpositions merge; a refused move (`status` not `HALT_OK`) is no child |
| tightening | before playing, `SearchPlayer.tighten` swaps adjacent absorbs and waits among the committed moves when the plan, replayed on a fork up to the next hyperspace after them (whose landing is the PRNG's), ends no worse in key in fewer frames; a swapped plan is played up to that hyperspace and the rest searched again from where it lands |
| execution | the committed moves are played on the session with the same programs (`prog.execute`) and each move's facts and machine key checked against the child that predicted it (`audit`, `lookahead_audit` in the run's JSON) |

Each parent's expansion is memoized on its machine key and carried into the next search, so
a replan re-expands only what the new root's beam adds.

## The move set

`moves.moves` generates, per board, numpy over the object and tile arrays of many boards:

* **absorb** — an object topping a keyboard-landable tile that is a tree, a sentry, a spent
  robot or boulder at or below the eye, or the Sentinel once it is the last enemy and the
  endgame is affordable; enemies first, then by energy value. Nothing once the Sentinel is
  gone: `$1B91` reads `objects_flags[0]` absolutely and refuses every later absorb.
* **hop** — `k` boulders (at most three), a robot and the transfer onto stackable ground
  (bare flat tile, boulder or platform) that raises the eye, affordable and leaving either a
  robot's energy or fuel in reach; ranked by height gained per energy, then fuel.
* **mount** — a transfer into a robot already standing higher.
* **wait** — `WAIT_QUANTUM` (60) frames.
* **relocate** — the hyperspace, wherever its 3-energy toll is in hand. Its landing is
  PRNG-driven; the child is wherever the machine puts the body.

Absorbs, hops and mounts are each capped at `branch` per parent. With the Sentinel gone the
platform tile takes a hop (no boulders, ranked first) or a mount whatever its height, and
relocating from the platform is the win (`compile_move("finish")`). A move's waits stop past
the flag stores of `kill_player` (`$1A05`), the toll underflow (`$217D`) and the win
(`$219B`), so a death or the win ends the move there (`Prog.guard`).

## The objective

`moves.lexicographic`: a child lives while the player does (a win counts as alive); among the
living the order is won, fewer enemies, fewer enemy-moves, home, unseen, higher eye, more
energy, the first key most significant. `keep_best` breaks ties to fewer frames, then the lower
position, so the order is total.

| key | read from | why it outranks the eye |
|---|---|---|
| enemy-moves | `Node.area`: the enemies left after each move of the line, summed | an enemy taken sooner counts less at every move after, so the lines that clear enemies first win; before any is in reach every line ties and the climb decides |
| home | the player's tile equals the platform's (`$0C19`/`$0C1A`), `do_hyperspace`'s own win test at `$2184` | with the Sentinel gone the platform is a hyperspace from the win, wherever it stands against the eye |
| unseen | the exposure bar `$0C4F` (`set_bar_state $194D`): bit 7 fully seen, drained; bit 6 partly seen, where an enemy spawns a meanie | a line under drain loses energy however high it stands, and a meanie's hyperspace lands where the PRNG puts it |

Every beam node at a ply has made as many moves, so the sums compare like with like; a move's
bound adds its best-case enemies left to its parent's sum (`search_player.line_bound`). A move
a meanie hyperspaces mid-way ends as the pan loop sees the body change (`H_HYPERSPACE`), a
refused move. A program that halts without facts stalled in a wait, and
`search_player.outcome_facts` raises.

## Live in VICE

Without `--emu`, VICE boots and records as for any live run and the search plans on an
emulated session of the same landscape (`play_player.emu_session`). Each committed move's
program is also `prog.interpret`ed on VICE and its `move_facts` compared with the session's
(`live_audit`, the entry as move 0). The first disagreement is logged, recorded as
`divergence` and ends the run; a win counts only with VICE's own `$0CDE` bit 6
(`landscape_done`). Every wait in a program is for a ROM pc and is bounded in emulated time on
both backends (PAL cycles natively, `$9630` frames on VICE, `vagrant_moses.driver.Driver.wait_frames`), so a bound
that runs out is a hang and raises; nothing branches on one. A divergence records where the
two programs' output records first part (`kbd_prog.first_difference`). The run's JSON is
`out/play_player_NNNN_search.json`, the AVI `renders/player_lsN_search.avi`
([media](media.md)).

## Tools

* `python -m driver.decision_audit N [--game wide] [--preset narrow] [--decisions 12]` plays
  the `--game` search's game once on the emulator, clones the machine before each move, and at
  each decision forces every candidate the search generates there on a fork and continues it
  with a fresh `--preset` search to the end. It reports won, alive, energy, eye and actions
  per candidate, the chosen one starred (`--out` writes the rows as JSON).
* `python -m driver.visibility_audit N... [--preset wide]` plays each board's search game,
  caching the RAM after every move, and on every tile whose object stack is entry's compares
  the ROM's enemy and player sight checks on that RAM against the entry RAM with the
  observers moved to where they stand.
* `python -m driver.prune_audit N [--preset wide]` records every fork of a board's search
  game with what the entry-time sight table (`sentinel.sight_table`) says of a hop's landing
  and whether a beam kept it, and scores pruning rules on forks and frames saved against
  kept forks lost.
* `driver.prog_trace.trace(bm, program, pcs, addrs)` interprets a program on a clone of an
  emulated session and returns its per-frame bytes and pc arrivals, to read a stalled move
  against the ROM.
* `python -m driver.trajectory N [--preset P] [--out out/traj]` plays a search game and
  saves the RAM at entry and after every move (`traj_NNNN.npz`, `trajectory.load`), to study
  the states of won games.
* `python -m driver.disasm START END... [--landscape N]` lists each hex address range of the
  in-play image through jennings' NMOS disassembler.
* `python -m driver.search_player N PLY [--preset P] [--each]` builds search ply `PLY`'s fork
  batches from the entry to landscape `N` (`ply_batches`) and times each `prog.forks`, a
  reproducible workload for profiling.
* `python -m driver.emu_suite` plays the suite boards with the search player on the emulator
  in parallel processes (`--preset`, `--jobs`, `--tabulate` re-reads a run).

## Results

`python -m driver.emu_suite --out docs/results/search.json --readme --jobs 1` plays the twelve suite
boards (0 42 60 110 298 321 335 373 1442 9716 9795 9950; the last three are the hardest in
`out/hardest_128.txt`) and regenerates the README results table from
`docs/results/search.json` and the live runs in `docs/results/live.json`. The README table is
the record; it is not repeated here.
