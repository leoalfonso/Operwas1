"""Pareto/convergence regression tests (Python stdlib unittest).

Run from the repository root:
    python -m unittest discover -s tests -p test_pareto_convergence.py -v

No pytest dependency is required, including when tests are discovered by
    python -m unittest discover -s tests -v
"""
import tempfile
import unittest
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import pandas as pd
import numpy as np

from src.utils.plotting_functions.pareto_convergence import (
    X, Y, ID, DD, pareto_front, select_points, normalized_hypervolume,
    plot_run_diagnostics, plot_hypervolume_convergence, load_objectives,
)


def history():
    return pd.DataFrame({
        ID: [0, 1, 2, 3, 4],
        X: [.4, .8, .5, .5, .8],
        Y: [1., .5, .8, .7, .5],
        DD: [.3, .5, .4, .4, .6],
    })


class ParetoConvergenceTests(unittest.TestCase):
    def test_exact_area_and_ties(self):
        d = load_objectives(history())
        front = pareto_front(d)
        self.assertEqual(set(front[ID]), {0, 1, 2})
        self.assertAlmostEqual(normalized_hypervolume(front, 1), .63, places=12)
        self.assertEqual(int(select_points(front)['compromise'][ID]), 2)

    def test_one_and_two_runs(self):
        d = history().sample(frac=1, random_state=1)
        with tempfile.TemporaryDirectory() as work:
            for runs, name in [
                ({'A0': d}, 'one'),
                ({'A0': d, 'B2': d.loc[d[ID] > 0].drop(columns=DD)}, 'two'),
            ]:
                path = Path(work) / name
                panels, hv = plot_run_diagnostics(
                    runs, path, checkpoints=(1, 3), dpi=70
                )
                self.assertEqual(len(panels), len(runs))
                self.assertTrue(
                    (hv.groupby('scenario').normalized_hypervolume.diff()
                      .dropna() >= -1e-12).all()
                )
                for name_out in (
                    'pareto_panels.png', 'pareto_panels.pdf',
                    'pareto_panel_summary.csv',
                    'hypervolume_convergence.png', 'hypervolume_convergence.pdf',
                    'hypervolume_convergence.csv', 'hypervolume_summary.csv',
                    'hypervolume_reference.json',
                ):
                    with self.subTest(output=name_out):
                        self.assertGreater((path / name_out).stat().st_size, 0)

    def test_missing_or_truncated_history(self):
        with tempfile.TemporaryDirectory() as work:
            path = Path(work)
            with self.assertRaisesRegex(ValueError, 'contiguous'):
                plot_hypervolume_convergence({'A0': history().drop(index=2)}, path)
            with self.assertRaisesRegex(ValueError, 'expected 6'):
                plot_hypervolume_convergence(
                    {'A0': history()}, path, expected_evaluations=6
                )

    def test_shared_scale(self):
        d = history()
        e = d.copy()
        e[Y] *= 2
        with tempfile.TemporaryDirectory() as work:
            hv = plot_hypervolume_convergence(
                {'A': d, 'B': e}, Path(work), checkpoints=(5,), dpi=70
            )
        self.assertTrue(np.allclose(
            hv.normalized_hypervolume.to_list(), [.315, .63],
            rtol=0, atol=1e-12,
        ))

    def test_missing_huang_values_preserve_evaluations(self):
        """Undefined Huang metrics must not remove valid objective evaluations."""
        d = history()
        d.loc[d[ID] == 2, DD] = np.nan
        out = load_objectives(d)
        self.assertEqual(len(out), len(d))
        self.assertEqual(out[DD].isna().sum(), 1)
        with tempfile.TemporaryDirectory() as work:
            path = Path(work)
            p, h = plot_run_diagnostics(
                {'B2': d}, path, n_checkpoints=5, dpi=70,
                expected_evaluations=5,
            )
            self.assertEqual(p.loc[0, 'missing_dd_evaluations'], 1)
            self.assertEqual(h.evaluations.max(), 5)
            self.assertTrue((path / 'pareto_panels.png').exists())

    def test_coverage_roundoff_not_outside_plot(self):
        d = history()
        d.loc[4, X] = 1.0000000000000004
        with tempfile.TemporaryDirectory() as work:
            p, _ = plot_run_diagnostics(
                {'A0': d}, Path(work), n_checkpoints=5, dpi=60
            )
        self.assertEqual(p.loc[0, 'points_outside_plot'], 0)


if __name__ == '__main__':
    unittest.main()
