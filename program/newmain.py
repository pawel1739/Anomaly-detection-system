"""Default entry point: offline causal analysis and reproducibility report.

The original InfluxDB/full-series implementation is preserved in git history.
Legacy density detectors under rules/ are retrospective, not trading signals.
"""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.reproduce import cli

if __name__ == '__main__':
    cli()
