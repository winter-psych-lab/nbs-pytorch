"""Compares a freshly generated run of scripts/generate_octave_reference.m
against the checked-in fixtures in tests/fixtures/octave_reference/.

Run by .github/workflows/tests.yml's octave-cross-check job right after
regenerating those outputs with a fresh GNU Octave install, so that a drift
between the vendored original NBS code (scripts/octave_reference/) and the
fixtures - which tests/test_octave_reference.py in turn compares the
PyTorch reimplementation against - is caught on every push instead of only
when someone remembers to regenerate the fixtures by hand.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

FIXTURES = Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "octave_reference"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fresh_dir", type=Path, help="Directory generate_octave_reference.m just wrote into")
    args = parser.parse_args(argv)

    fresh_stat = np.loadtxt(args.fresh_dir / "octave_observed_test_stat.txt")
    fixture_stat = np.loadtxt(FIXTURES / "octave_observed_test_stat.txt")
    np.testing.assert_allclose(fresh_stat, fixture_stat, atol=1e-8)

    fresh_adj = np.loadtxt(args.fresh_dir / "octave_component_1.txt")
    fixture_adj = np.loadtxt(FIXTURES / "octave_component_1.txt")
    np.testing.assert_array_equal(fresh_adj, fixture_adj)

    print(
        "Fresh Octave run (original NBSglm.m/NBSstats.m) matches the checked-in "
        "fixtures: observed test statistic to 1e-8, detected component edge set exactly."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
