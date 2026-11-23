"""Plot identities must survive incomplete task/seed coverage."""

import pytest
from curves import plot

matplotlib = pytest.importorskip("matplotlib", reason="Curve rendering requires matplotlib")
matplotlib.use("Agg")
from matplotlib import pyplot as plt  # noqa: E402


def render(monkeypatch, tmp_path, seeds_by_task):
    figures = []
    subplots = plt.subplots

    def capture(*args, **kwargs):
        figure, axes = subplots(*args, **kwargs)
        figures.append(figure)
        return figure, axes

    monkeypatch.setattr(plt, "subplots", capture)
    rows = [
        {
            "task": task,
            "seed": seed,
            "round": number,
            "vs_pytorch": 1 + number + seed / 10,
            "vs_baseline": 2 + number + seed / 10,
        }
        for task, seeds in seeds_by_task.items()
        for seed in seeds
        for number in (0, 1)
    ]
    plot(rows, tmp_path / "curves")
    for extension in ("png", "pdf", "svg"):
        assert (tmp_path / f"curves.{extension}").stat().st_size > 0
    return figures[0]


def seed_lines(axis):
    return {line.get_label(): line for line in axis.lines if line.get_label().startswith("Seed ")}


def style(line):
    return line.get_color(), line.get_marker(), line.get_linestyle()


def test_seed_styles_match_across_tasks_with_missing_seeds(monkeypatch, tmp_path):
    figure = render(monkeypatch, tmp_path, {"a": [0, 2], "b": [0, 1, 2]})
    lines = [seed_lines(axis) for axis in figure.axes]
    assert style(lines[0]["Seed 2"]) == style(lines[1]["Seed 2"])
    assert style(lines[0]["Seed 2"]) == style(lines[2]["Seed 2"])
    assert style(lines[1]["Seed 2"]) == style(lines[3]["Seed 2"])
    assert list(lines[0]["Seed 2"].get_xdata()) == [0, 1]
    assert list(lines[0]["Seed 2"].get_ydata()) == [1.2, 2.2]
    assert list(lines[2]["Seed 2"].get_ydata()) == [2.2, 3.2]


def test_legend_includes_seeds_absent_from_first_task(monkeypatch, tmp_path):
    figure = render(monkeypatch, tmp_path, {"a": [2], "b": [0, 1, 2]})
    legend = figure.legends[0]
    assert [text.get_text() for text in legend.get_texts()] == ["Seed 0", "Seed 1", "Seed 2"]
    lines = seed_lines(figure.axes[1])
    assert [style(line) for line in legend.get_lines()] == [
        style(lines[f"Seed {seed}"]) for seed in (0, 1, 2)
    ]
    assert set(seed_lines(figure.axes[0])) == {"Seed 2"}


def test_complete_seed_coverage_keeps_existing_styles(monkeypatch, tmp_path):
    figure = render(monkeypatch, tmp_path, {"a": [0, 1, 2], "b": [0, 1, 2]})
    expected = [("#0072B2", "o", "-"), ("#D55E00", "s", "--"), ("#009E73", "^", "-.")]
    for axis in figure.axes:
        lines = seed_lines(axis)
        assert [style(lines[f"Seed {seed}"]) for seed in (0, 1, 2)] == expected
