import numpy as np

import analyze
from build_dataset import LABELS


def test_top_confusions_skip_the_diagonal_and_sort_by_count():
    m = np.zeros((8, 8), dtype=int)
    m[0, 0], m[0, 7], m[3, 6] = 5, 2, 3
    assert analyze.top_confusions(m) == [f"{LABELS[3]} read as {LABELS[6]}: 3", f"{LABELS[0]} read as {LABELS[7]}: 2"]


def test_report_is_written_from_the_saved_scores():
    analyze.main()
    text = (analyze.ROOT / "results" / "error_analysis.md").read_text()
    assert "## Challenge set" in text and "| promise |" in text
