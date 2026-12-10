#!/usr/bin/env python
"""Virtual CFO - command-line entry point.

    python run_cfo.py                       # analyse everything in ./input, write to ./output
    python run_cfo.py --stage forecast      # re-run one agent using earlier agents' saved outputs
    python run_cfo.py --opening-cash 250000 --horizon 18 --company "Acme Inc"
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from vcfo.config import Config, SettingsError  # noqa: E402
from vcfo.orchestrator import (STAGES, DataValidationError, HandoffValidationError, LoaderError,  # noqa: E402
                               run_pipeline, setup_logging)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Virtual CFO multi-agent financial analysis")
    ap.add_argument("--input", default=str(ROOT / "input"), help="folder with CSV/Excel files (default ./input)")
    ap.add_argument("--output", default=str(ROOT / "output"), help="output folder (default ./output)")
    ap.add_argument("--stage", default="all", choices=["all", "validate", *STAGES],
                    help="run everything (default), only validation, or a single agent")
    ap.add_argument("--company", dest="company_name", help="company name for report headings")
    ap.add_argument("--opening-cash", dest="opening_cash", type=float, help="cash balance at the start of the data")
    ap.add_argument("--horizon", dest="forecast_horizon", type=int, help="forecast months (1-36, default 12)")
    ap.add_argument("--currency-symbol", dest="currency_symbol", help="e.g. $, EUR , GBP , Rs ")
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):   # currency symbols such as ₹ on a cp1252 console or pipe
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")

    output = Path(args.output)
    log = setup_logging(output, args.verbose)
    try:
        cfg = Config.load(Path(args.input), output, {k: getattr(args, k) for k in
                                                     ("company_name", "opening_cash", "forecast_horizon",
                                                      "currency_symbol")})
        ctx = run_pipeline(cfg, args.stage, log)
    except (LoaderError, DataValidationError) as exc:
        log.error("Input problem: %s", exc)
        return 2
    except HandoffValidationError as exc:
        log.error("Pipeline stopped - %s", exc)
        return 3
    except SettingsError as exc:
        log.error("Settings problem: %s", exc)
        return 4
    except ValueError as exc:
        log.error("Configuration problem: %s", exc)
        return 4

    print("\nOutputs:")
    for name, path in ctx.outputs.items():
        print(f"  {name:<24} {Path(path).resolve()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
