import os
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

import lab12  # noqa: E402


def fake_df(n=80):
    rng = np.random.default_rng(1)
    df = pd.DataFrame({
        "age": rng.integers(30, 75, n),
        "sex": rng.integers(0, 2, n),
        "trestbps": rng.integers(100, 180, n),
        "chol": rng.integers(150, 350, n),
        "thalach": rng.integers(90, 200, n),
        "oldpeak": rng.random(n) * 4,
        "num": rng.integers(0, 3, n),
    })
    df["disease"] = (df["num"] > 0).astype(int)
    df["status"] = df["disease"].map(lab12.LABELS)
    df["sex_name"] = df["sex"].map({0: "Жінки", 1: "Чоловіки"})
    return df


class PlotTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.old = lab12.OUT_DIR
        lab12.OUT_DIR = self.tmp.name
        self.df = fake_df()

    def tearDown(self):
        lab12.OUT_DIR = self.old
        self.tmp.cleanup()

    def check(self, func, name):
        path = func(self.df)
        self.assertEqual(os.path.basename(path), name)
        self.assertGreater(os.path.getsize(path), 1000)

    def test_line(self):
        self.check(lab12.plot_line, "line.png")

    def test_hist(self):
        self.check(lab12.plot_hist, "histogram.png")

    def test_scatter(self):
        self.check(lab12.plot_scatter, "scatterplot.png")

    def test_bar(self):
        self.check(lab12.plot_bar, "barplot.png")

    def test_pie(self):
        self.check(lab12.plot_pie, "pie.png")

    def test_heatmap(self):
        self.check(lab12.plot_heatmap, "heatmap.png")

    def test_box(self):
        self.check(lab12.plot_box, "boxplot.png")


if __name__ == "__main__":
    unittest.main()
