"""Rolling-origin evaluation (PROTOCOL_v2 amendment A3, ROADMAP B7): the v2 E3/E6 decision rule
run once per train/test period over 1990-2026, with a point-in-time universe, then combined.

    PYTHONPATH=src uv run --frozen --project envs/gpu python experiments/rolling.py <command>

Commands
--------
list                 print the periods.
panels               per period: index members, eligible tickers, screened data errors and the
                     100-stock panel (``results_v3/<period>/panel.json``, ``panels.csv``). Fast
                     (about 20 s per period); run it first: it fails early if the data files are
                     missing or a period has fewer than 100 eligible stocks.
run                  run the experiment steps of every selected period, in period order. Each step
                     is one ``experiments/v2.py`` call with the period's environment; a finished
                     step leaves ``results_v3/<period>/done/<step>`` and is skipped next time, and
                     the experiment checkpoints resume a step that was interrupted. Safe to stop
                     and relaunch at any time.
aggregate            collect the per-period verdicts into ``results_v3/rolling_verdicts.csv`` and
                     ``results_v3/rolling_summary.csv`` (counts per model and Holm-adjusted
                     anchored p-values across periods) and print the summary. Each period also
                     gets its mean VIX over TRAIN and TEST and their ratio (regime labels from
                     ``data/indices_daily.csv``; descriptive, not part of the decision rule).
status               which steps are done for each period.

Options: ``--periods p01,p02`` (default: all), ``--workers N`` (default: from free memory, at
most 4), ``--with-e4`` (also the Markowitz experiment E4 per period), ``--quick`` (smoke settings
on the CPU, outputs under ``results_v3_quick/``: for testing the chain, not for results),
``--dry-run`` (print the commands only).

Design (fixed in amendment A3 before any result on the new periods)
--------------------------------------------------------------------
* Data: ``data/sp500_hist_1990_2026.csv`` (every S&P 500 member since 1990, delisted included),
  returns from ``TOT_RETURN_INDEX_GROSS_DVDS`` (dividends reinvested), month-end composition
  ``data/spx_composition_monthly.csv``.
* Periods: TRAIN = the 5 years before the origin, TEST = the 2.5 years from the origin; origins
  every 2.5 years, on the grid of the v2 split (origin 2023-01-01), from 1995-07-01 to
  2025-07-01. Thirteen periods; the last TEST is partial (2025-07-01 to the end of the data,
  about 1.4 years) and is reported separately.
* Universe: members of the index at the last month-end before the origin, with a complete price
  history over TRAIN and TEST (``data.complete_universe``) and not flagged by the data-error
  screen over the period (``data.anomaly_screen``); panel = 100 of them, ``PANEL_SEED``.
  Requiring a complete TEST history drops the members delisted during TEST (a look-ahead limited
  to the 2.5-year horizon; the count is in ``panels.csv``).
* Per period, exactly the v2 settings: E3 parts fit, power + realvol (critic banks), pooled,
  stylized, likelihood; E6 (QuantGAN) fit, pooled, stylized; the E3/E6 verdicts.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_CSV = "data/sp500_hist_1990_2026.csv"
COMPOSITION_CSV = "data/spx_composition_monthly.csv"
PRICE_FIELD = "TOT_RETURN_INDEX_GROSS_DVDS"
INDICES_CSV = "data/indices_daily.csv"
DATA_END = "2026-12-04"
MIN_ELIGIBLE = 100


def _periods() -> list[dict[str, str]]:
    """Origins every 2.5 years on the grid of the v2 split; TRAIN 5 years, TEST 2.5 years."""
    out = []
    origins = [(y, m) for y in range(1995, 2026) for m in (1, 7)]
    origins = [(y, m) for (y, m) in origins if (y * 12 + m - (2023 * 12 + 1)) % 30 == 0]
    for k, (y, m) in enumerate(origins, 1):
        def ym(months: int) -> tuple[int, int]:
            t = y * 12 + (m - 1) + months
            return t // 12, t % 12 + 1
        ty, tm = ym(-60)
        ey, em = ym(30)
        last = f"{ey:04d}-{em:02d}-01"
        test_end = min(_day_before(last), DATA_END)
        out.append({
            "id": f"p{k:02d}_{y}{'H1' if m == 1 else 'H2'}",
            "train": f"{ty:04d}-{tm:02d}-01,{_day_before(f'{y:04d}-{m:02d}-01')}",
            "test": f"{y:04d}-{m:02d}-01,{test_end}",
            "universe_date": f"{y:04d}-{m:02d}-01",
            "partial": test_end == DATA_END,
        })
    return out


def _day_before(iso: str) -> str:
    import datetime as dt
    return (dt.date.fromisoformat(iso) - dt.timedelta(days=1)).isoformat()


PERIODS = _periods()


def period_env(p: dict[str, str], quick: bool) -> dict[str, str]:
    base = "results_v3_quick" if quick else "results_v3"
    env = dict(os.environ)
    env.update({
        "PYTHONPATH": str(ROOT / "src"),
        "SYNTHVAL_DATA_CSV": DATA_CSV, "SYNTHVAL_COMPOSITION_CSV": COMPOSITION_CSV,
        "SYNTHVAL_PRICE_FIELD": PRICE_FIELD, "SYNTHVAL_TRAIN": p["train"],
        "SYNTHVAL_TEST": p["test"], "SYNTHVAL_UNIVERSE_DATE": p["universe_date"],
        "SYNTHVAL_RESULTS_DIR": f"{base}/{p['id']}",
        "SYNTHVAL_TAB_DIR": f"{base}/{p['id']}/tables",
        "SYNTHVAL_FIG_DIR": f"{base}/{p['id']}/figures",
        "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
    })
    if quick:
        env["SYNTHVAL_DEVICE"] = env.get("SYNTHVAL_DEVICE_QUICK", "cpu")
    return env


def default_workers(mb_per_worker: int = 1500, reserve_mb: int = 2600, wmax: int = 4) -> int:
    """Workers that fit in the free memory (as ``run_v2.sh``); 4 when /proc/meminfo is absent."""
    try:
        with open("/proc/meminfo") as fh:
            avail = next(int(line.split()[1]) // 1024 for line in fh
                         if line.startswith("MemAvailable"))
    except (OSError, StopIteration):
        return wmax
    return max(1, min(wmax, (avail - reserve_mb) // mb_per_worker))


def steps(workers: int, with_e4: bool) -> list[tuple[str, list[str], dict[str, str]]]:
    """(step name, v2.py arguments, extra environment) in run order (as run_v2.sh)."""
    w = str(workers)
    batched = {"SYNTHVAL_BATCHED": "1"}
    out = [
        ("e3_fit", ["e3", "--part", "fit", "--workers", w], {}),
        ("e3_power_realvol", ["e3", "--part", "power,realvol", "--workers", "1"], batched),
        ("e3_pooled", ["e3", "--part", "pooled", "--workers", w], {}),
        ("e3_stylized_likelihood", ["e3", "--part", "stylized,likelihood", "--workers", w], {}),
        ("e6_fit", ["e6", "--part", "fit", "--workers", "1"], {}),
        ("e6_pooled_stylized", ["e6", "--part", "pooled,stylized", "--workers", w], {}),
    ]
    if with_e4:
        out += [
            ("e4_utility", ["e4", "--part", "utility", "--workers", w], {}),
            ("e4_tests_placebo", ["e4", "--part", "tests,placebo", "--workers", w], {}),
            ("e4_link", ["e4", "--part", "link"], {}),
        ]
    out += [("e3_outputs", ["e3", "--plots-only"], {}), ("e6_outputs", ["e6", "--plots-only"], {})]
    if with_e4:
        out.append(("e4_outputs", ["e4", "--plots-only"], {}))
    return out


def select(arg: str | None) -> list[dict[str, str]]:
    if not arg or arg == "all":
        return PERIODS
    want = [a.strip() for a in arg.split(",") if a.strip()]
    by_key = {p["id"]: p for p in PERIODS} | {p["id"][:3]: p for p in PERIODS}
    unknown = [a for a in want if a not in by_key]
    if unknown:
        raise SystemExit(f"unknown periods {unknown}; see 'rolling.py list'")
    return [by_key[a] for a in want]


def base_dir(quick: bool) -> Path:
    return ROOT / ("results_v3_quick" if quick else "results_v3")


def _check_data() -> None:
    missing = [f for f in (DATA_CSV, COMPOSITION_CSV) if not (ROOT / f).is_file()]
    if missing:
        raise SystemExit(f"missing data files {missing}: they are not in git (vendor licence), "
                         "copy them into data/ first (docs/HANDOVER_v3.md, step 3)")


# --------------------------------------------------------------------------------------------
def cmd_list(args: argparse.Namespace) -> None:
    for p in PERIODS:
        tr, te = p["train"].split(","), p["test"].split(",")
        print(f"{p['id']}  TRAIN {tr[0]} .. {tr[1]}  TEST {te[0]} .. {te[1]}"
              f"{'  (partial TEST)' if p['partial'] else ''}")


_PANEL_CODE = r"""
import json, sys
from synthval import config, data
members = data.index_members(config.UNIVERSE_DATE)
prices = data.load_prices()
complete = data.complete_universe(prices, data._universe_start(prices), config.FULL[1], exclude=())
in_index = [t for t in complete if t in set(members)]
excluded = data.default_exclusions()
eligible = data.panel_tickers(None)
out = {"universe_date": config.UNIVERSE_DATE, "train": list(config.TRAIN),
       "test": list(config.TEST), "n_members": len(members),
       "n_members_complete": len(in_index), "n_members_incomplete": len(members) - len(in_index),
       "excluded": excluded, "n_eligible": len(eligible)}
if len(eligible) >= config.N_PANEL:
    panel = data.panel_tickers()
    tr, te = data.load_panel(panel)
    out.update({"panel": panel, "n_train_days": len(tr), "n_test_days": len(te)})
print("PANEL_JSON " + json.dumps(out))
"""


def cmd_panels(args: argparse.Namespace) -> None:
    _check_data()
    rows = []
    for p in select(args.periods):
        env = period_env(p, args.quick)
        res = subprocess.run([sys.executable, "-c", _PANEL_CODE], env=env, cwd=ROOT,
                             capture_output=True, text=True)
        if res.returncode != 0:
            raise SystemExit(f"{p['id']}: panel check failed\n{res.stderr[-3000:]}")
        line = next(x for x in res.stdout.splitlines() if x.startswith("PANEL_JSON "))
        info = json.loads(line[len("PANEL_JSON "):])
        out = base_dir(args.quick) / p["id"]
        out.mkdir(parents=True, exist_ok=True)
        (out / "panel.json").write_text(json.dumps({**p, **info}, indent=1))
        rows.append({"period": p["id"], "train": p["train"], "test": p["test"],
                     "partial": p["partial"], **{k: v for k, v in info.items()
                                                 if k.startswith("n_")},
                     "excluded": " ".join(info["excluded"])})
        print(f"{p['id']}: {info['n_members']} members, {info['n_members_complete']} with a "
              f"complete history, {len(info['excluded'])} screened out, "
              f"{info['n_eligible']} eligible; TRAIN {info.get('n_train_days', '-')} / TEST "
              f"{info.get('n_test_days', '-')} days", flush=True)
        if info["n_eligible"] < MIN_ELIGIBLE:
            raise SystemExit(f"{p['id']}: only {info['n_eligible']} eligible stocks (< 100)")
    if rows:
        with open(base_dir(args.quick) / "panels.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)


def cmd_run(args: argparse.Namespace) -> None:
    _check_data()
    workers = args.workers or default_workers()
    log_dir = base_dir(args.quick) / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    for p in select(args.periods):
        env0 = period_env(p, args.quick)
        done = base_dir(args.quick) / p["id"] / "done"
        done.mkdir(parents=True, exist_ok=True)
        for name, argv, extra in steps(workers, args.with_e4):
            if (done / name).exists() and not args.redo:
                continue
            argv = argv + (["--quick"] if args.quick and "--plots-only" not in argv else [])
            if args.quick and argv[0] == "e6" and "--quick" in argv:
                argv.append("--no-probe")
            cmd = [sys.executable, "experiments/v2.py", *argv]
            print(f"=== {time.strftime('%F %T')} {p['id']} START {name}: {' '.join(argv)}",
                  flush=True)
            if args.dry_run:
                continue
            t0 = time.time()
            with open(log_dir / f"{p['id']}.log", "a") as log:
                log.write(f"=== {time.strftime('%F %T')} START {name}: {' '.join(cmd)}\n")
                log.flush()
                rc = subprocess.run(cmd, env={**env0, **extra}, cwd=ROOT, stdout=log,
                                    stderr=subprocess.STDOUT).returncode
                log.write(f"=== {time.strftime('%F %T')} END (exit {rc}) {name}\n")
            print(f"=== {time.strftime('%F %T')} {p['id']} END (exit {rc}) {name} "
                  f"[{(time.time() - t0) / 60:.1f} min]", flush=True)
            if rc != 0:
                raise SystemExit(f"{p['id']} step {name} failed (exit {rc}); see "
                                 f"{log_dir / (p['id'] + '.log')}. Relaunching resumes here.")
            (done / name).write_text(time.strftime("%F %T") + "\n")


def cmd_status(args: argparse.Namespace) -> None:
    names = [s[0] for s in steps(1, args.with_e4)]
    for p in select(args.periods):
        d = base_dir(args.quick) / p["id"] / "done"
        ok = [n for n in names if (d / n).exists()]
        print(f"{p['id']}: {len(ok)}/{len(names)} steps done"
              + ("" if len(ok) == len(names) else f" (next: {names[len(ok)]})"))


def _holm(pvals: list[float]) -> list[float]:
    order = sorted(range(len(pvals)), key=lambda i: pvals[i])
    adj, run = [0.0] * len(pvals), 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (len(pvals) - rank) * pvals[i]))
        adj[i] = run
    return adj


def vix_by_period() -> dict[str, dict[str, float]]:
    """Mean VIX over each period's TRAIN and TEST and their ratio (regime labels; descriptive).

    Read from ``data/indices_daily.csv`` (column ``VIX Index``); empty if the file is absent.
    Not part of the decision rule.
    """
    f = ROOT / INDICES_CSV
    if not f.is_file():
        return {}
    with open(f, encoding="utf-8") as fh:
        rows = list(csv.reader(fh, delimiter=";"))
    j = rows[0].index("VIX Index")
    vix = [(r[0], float(r[j])) for r in rows[2:] if r[j]]
    out = {}
    for p in PERIODS:
        def mean(period: str) -> float:
            a, b = period.split(",")
            vals = [v for d, v in vix if a <= d <= b]
            return sum(vals) / len(vals) if vals else float("nan")
        tr, te = mean(p["train"]), mean(p["test"])
        out[p["id"]] = {"vix_train": round(tr, 2), "vix_test": round(te, 2),
                        "vix_ratio": round(te / tr, 3)}
    return out


def cmd_aggregate(args: argparse.Namespace) -> None:
    keep = ["model", "verdict", "rel_p_combined", "delta_median", "abs_p_combined",
            "power_rule", "power_rule_design", "boundary_rule"]
    rows = []
    vix = vix_by_period()
    for p in select(args.periods):
        d = base_dir(args.quick) / p["id"]
        for exp in ("e3", "e6"):
            sub = f"{exp}_quick" if args.quick else exp
            f = d / sub / f"{exp}_verdicts.csv"
            if not f.is_file():
                continue
            with open(f) as fh:
                for r in csv.DictReader(fh):
                    rows.append({"period": p["id"], "train": p["train"], "test": p["test"],
                                 "partial": p["partial"], **vix.get(p["id"], {}),
                                 **{k: r.get(k, "") for k in keep}})
    if not rows:
        raise SystemExit("no verdicts found: run the periods first")
    out = base_dir(args.quick)
    with open(out / "rolling_verdicts.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    summary = []
    for model in dict.fromkeys(r["model"] for r in rows):
        mr = [r for r in rows if r["model"] == model and r["partial"] is False]
        ps = [float(r["rel_p_combined"]) for r in mr if r["rel_p_combined"] not in ("", "nan")]
        holm = _holm(ps) if ps else []
        counts = {v: sum(1 for r in mr if r["verdict"] == v)
                  for v in ("BAD", "GOOD", "INCONCLUSIVE", "INVALID")}
        summary.append({"model": model, "n_periods": len(mr), **{f"n_{k}": v
                        for k, v in counts.items()},
                        "n_BAD_holm": sum(1 for q in holm if q <= 0.05),
                        "min_holm_p": min(holm) if holm else ""})
    with open(out / "rolling_summary.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(summary[0]))
        w.writeheader()
        w.writerows(summary)
    periods = list(dict.fromkeys(r["period"] for r in rows))
    print("verdict per period (full periods; the partial last period is in the CSV):")
    print("model".ljust(10) + "".join(p[:3].rjust(6) for p in periods))
    for model in dict.fromkeys(r["model"] for r in rows):
        cells = {r["period"]: r["verdict"][:4] for r in rows if r["model"] == model}
        print(model.ljust(10) + "".join(cells.get(p, "-").rjust(6) for p in periods))
    if vix:
        print("mean VIX, TRAIN -> TEST:  " + "  ".join(
            f"{p[:3]} {vix[p]['vix_train']:.0f}->{vix[p]['vix_test']:.0f}" for p in periods
            if p in vix))
    print(f"\nwrote {out / 'rolling_verdicts.csv'} and {out / 'rolling_summary.csv'}")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("command", choices=["list", "panels", "run", "status", "aggregate"])
    ap.add_argument("--periods", default=None, help="comma-separated ids (p01 or p01_1995H2)")
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--with-e4", action="store_true", help="also run E4 (Markowitz) per period")
    ap.add_argument("--quick", action="store_true", help="smoke settings on the CPU (testing)")
    ap.add_argument("--redo", action="store_true", help="rerun steps already marked done")
    ap.add_argument("--dry-run", action="store_true", help="print the commands only")
    args = ap.parse_args(argv)
    {"list": cmd_list, "panels": cmd_panels, "run": cmd_run, "status": cmd_status,
     "aggregate": cmd_aggregate}[args.command](args)


if __name__ == "__main__":
    main()
