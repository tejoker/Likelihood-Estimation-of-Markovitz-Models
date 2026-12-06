# Handover v3: the rolling-origin runs on the extended data (2026-12-06)

**What this is:** the v2 decision rule (is synthetic data as close to future real returns as the
real past is?) run on 13 train/test periods from 1990 to 2026 instead of one, with the stocks that
were really in the S&P 500 at each date. The design is fixed in amendment A3 at the end of
[`PROTOCOL_v2.md`](PROTOCOL_v2.md); the code is `experiments/rolling.py`.

**What you run:** one command. It works through the 13 periods in order. Each period is 8 steps
(E3: fit, power and realvol designs, pooled tests, stylized facts and likelihood; E6: QuantGAN
training and tests; then the verdict tables). It is the same kind of run as the v2 handover you
did on the RTX 3070, about 13 times over.

**How long:** a few GPU hours per period, so roughly **1.5 to 3 days** in total. Step 6 measures
it on the first period.

**Stopping is safe.** Every finished step is marked done, and inside a step the experiments save
checkpoints. Relaunching the same command skips what is done and resumes the rest.

## You need

- The machine of the v2 handover: Linux, NVIDIA GPU, `nvidia-smi` showing `CUDA Version` 13.2
  or higher, at least 4 GB of GPU memory and 8 GB of free RAM.
- About 3 GB of free disk for the results and checkpoints (on top of the 5.6 GB GPU environment
  you already have).
- [uv](https://docs.astral.sh/uv/getting-started/installation/).
- Two files sent to you privately (not in git: the data are licensed):
  - `synthval_v3_data_2026-12-06.tar.gz` (66 MB);
  - `synthval_v3_data_2026-12-06.tar.gz.sha256`.

## Steps

**1. Get the code** (new branch `armand/v3-rolling`):
```bash
cd Likelihood-Estimation-of-Markovitz-Models      # your clone from the v2 handover
git fetch origin
git switch armand/v3-rolling
git pull
```
(Fresh clone instead: `git clone --branch armand/v3-rolling
https://github.com/tejoker/Likelihood-Estimation-of-Markovitz-Models.git`.)

**2. Check the GPU environment** (already installed for the v2 handover; `uv sync` is a no-op
then):
```bash
uv sync --frozen --project envs/gpu
PYTHONPATH=src uv run --frozen --project envs/gpu python -c \
  "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```
Expected: `2.15.0+cu132 True <your GPU name>`.

**3. Unpack the data** at the repository root, after checking the archive:
```bash
(cd /path/to/folder/with/archive && sha256sum -c synthval_v3_data_2026-12-06.tar.gz.sha256)
tar xzf /path/to/folder/with/archive/synthval_v3_data_2026-12-06.tar.gz
sha256sum data/sp500_hist_1990_2026.csv data/spx_composition_monthly.csv
```
The last command must print:
```
1cf49cb5b51b0a4f3be21c46f0e12073fb2c7d5a9b8518611456ad5393faf5c3  data/sp500_hist_1990_2026.csv
5e5ee8d7a7620964456d31e229959181971282a3588ed1809260f870e2eac649  data/spx_composition_monthly.csv
```

**4. Run the tests of the new code** (one minute):
```bash
PYTHONPATH=src uv run --frozen --project envs/gpu python -m pytest tests/test_rolling.py tests/test_data.py -q
```
Everything must pass.

**5. Check the 13 panels** (about 5 minutes; it stops at the first problem):
```bash
PYTHONPATH=src uv run --frozen --project envs/gpu python experiments/rolling.py panels
```
It prints one line per period. The numbers must be exactly these (they were computed on the
same files):

| Period | TRAIN | TEST | Eligible stocks | TRAIN / TEST days |
|---|---|---|---|---|
| p01 | 1990-07 .. 1995-06 | 1995-07 .. 1997-12 | 437 | 1275 / 642 |
| p02 | 1993-01 .. 1997-12 | 1998-01 .. 2000-06 | 402 | 1274 / 630 |
| p03 | 1995-07 .. 2000-06 | 2000-07 .. 2002-12 | 420 | 1272 / 627 |
| p04 | 1998-01 .. 2002-12 | 2003-01 .. 2005-06 | 446 | 1257 / 629 |
| p05 | 2000-07 .. 2005-06 | 2005-07 .. 2007-12 | 420 | 1256 / 629 |
| p06 | 2003-01 .. 2007-12 | 2008-01 .. 2010-06 | 440 | 1258 / 629 |
| p07 | 2005-07 .. 2010-06 | 2010-07 .. 2012-12 | 454 | 1258 / 630 |
| p08 | 2008-01 .. 2012-12 | 2013-01 .. 2015-06 | 463 | 1259 / 628 |
| p09 | 2010-07 .. 2015-06 | 2015-07 .. 2017-12 | 439 | 1258 / 631 |
| p10 | 2013-01 .. 2017-12 | 2018-01 .. 2020-06 | 453 | 1259 / 628 |
| p11 | 2015-07 .. 2020-06 | 2020-07 .. 2022-12 | 466 | 1259 / 631 |
| p12 | 2018-01 .. 2022-12 | 2023-01 .. 2025-06 | 476 | 1259 / 624 |
| p13 | 2020-07 .. 2025-06 | 2025-07 .. 2026-12-04 (partial) | 474 | 1255 / 361 |

A different number means the data files differ: stop and get in touch.

**5b. Smoke test of the whole chain** (reduced settings, about 15-30 minutes): runs the 8 steps
of the shortest period with tiny replication counts, outputs in `results_v3_quick/` (not in git,
delete it afterwards). It catches a crash before the real run takes the machine for days.
```bash
PYTHONPATH=src uv run --frozen --project envs/gpu python experiments/rolling.py run --periods p13 --quick
```
Every step must end with `exit 0`. If one fails, send `results_v3_quick/logs/p13_2025H2.log`
and wait for a fix (`git pull`) before step 6.

**6. Launch.** Detached, so it survives closing the terminal:
```bash
mkdir -p results_v3/logs
PYTHONPATH=src setsid nohup uv run --frozen --project envs/gpu python experiments/rolling.py run \
  >> results_v3/logs/rolling.log 2>&1 < /dev/null &
```
The number of CPU workers is chosen from the free memory (at most 4), as in the v2 scripts. Add
`--workers N` to force it.

**7. Monitor.**
```bash
tail -f results_v3/logs/rolling.log      # one START / END line per step, with its duration
PYTHONPATH=src uv run --frozen --project envs/gpu python experiments/rolling.py status
tail -f results_v3/logs/p01_1995H2.log   # full output of the steps of one period
nvidia-smi                               # the GPU should be busy during most steps
```
After the first period (p01) finishes, the step durations in `rolling.log` give the total: about
13 times the time of p01 (p13 is shorter). Send that estimate.

**8. Pause, stop and restart.**
- `bash experiments/v2ctl.sh pause` freezes the run, `resume` continues it. Nothing is lost.
- `bash experiments/v2ctl.sh stop` ends the current step; the runner then stops by itself.
  Finished steps and checkpoints are kept.
- After a stop, a crash or a reboot: run the command of step 6 again. It resumes.

**9. When it has finished,** the last line of `rolling.log` is the END of `p13_2025H2 ...
e6_outputs` with exit 0, and `status` shows 8/8 for every period. Then build the summary:
```bash
PYTHONPATH=src uv run --frozen --project envs/gpu python experiments/rolling.py aggregate
```
It prints a table of verdicts (models x periods) and writes `results_v3/rolling_verdicts.csv` and
`results_v3/rolling_summary.csv`.

**10. Send the results back.**
- **With push access:**
  ```bash
  git add results_v3
  git commit -m "v3: rolling-origin runs (13 periods) on <your GPU>"
  git push origin armand/v3-rolling
  ```
  `.gitignore` keeps checkpoints, logs and model-fit files out of git.
- **Otherwise:**
  ```bash
  tar czf results_v3_final.tar.gz --exclude='*/checkpoints' --exclude='*/fits/*.pkl' \
    --exclude='results_v3/logs' results_v3
  ```
- **In both cases,** also send `results_v3/logs/` (not in git; it documents the run).

## Do not

- **Do not edit** `src/synthval/`, `experiments/` or `envs/gpu/` during the run, and do not run
  `uv lock` or `uv add`. Checkpoint keys hash the code and settings: a change silently restarts
  steps from zero, and the run would no longer match amendment A3.
- **Do not pass `--redo` or `--fresh`.** They discard finished work.
- **Do not run two copies at once.** They would write to the same folders.
- **Do not commit, upload or share** the data archive or anything in `data/`. The data are
  licensed. The model-fit files (`*/fits/*.pkl`) also contain real return series: keep them
  local.

## Troubleshooting

- **A step fails** (`rolling.log` shows `exit 1` and the runner stops): read the end of
  `results_v3/logs/<period>.log`. If it is a transient problem (out of memory, GPU busy,
  reboot), relaunch step 6: it resumes at the failed step. If the same step fails twice, stop
  and send that log.
- **CUDA out of memory:** close other programs using the GPU (the run needs about 3 GB).
- **Out of RAM** (the process is killed): relaunch with `--workers 2`.
- **`missing data files`:** step 3 was not done in the repository root.
- **`torch.cuda.is_available()` is False:** driver older than CUDA 13.2. Update the driver; do
  not change the torch version.

## If you run this with Claude Code

Give Claude this file and let it do steps 1 to 9. Ground rules for Claude:

- **Allowed:** run the commands of this guide, read logs, diagnose a failure, relaunch the
  runner after a transient failure, report progress and time estimates.
- **Ask first:** anything not in this guide, in particular any edit to the code or settings,
  `--redo`, `--fresh`, deleting files under `results_v3/`, or committing and pushing.
- **Never:** commit or upload anything from `data/` or `*/fits/*.pkl`, or "fix" a failing
  experiment by changing its code or parameters. A failure that is not transient is reported,
  with the log, not patched.
- Useful context for Claude: `experiments/rolling.py` (its docstring explains every command),
  amendment A3 in `docs/PROTOCOL_v2.md`, and `docs/HANDOVER.md` (the v2 handover, same
  environment and same `v2ctl.sh` controls).
