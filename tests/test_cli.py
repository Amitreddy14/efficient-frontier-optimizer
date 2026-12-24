import pytest

from efficient_frontier.cli import main


def test_writes_the_chart_and_prints_the_answer(tmp_path, capsys):
    output = tmp_path / "chart.html"
    assert main(["--portfolios", "100", "--output", str(output)]) == 0
    printed = capsys.readouterr().out
    assert "Max Sharpe" in printed
    assert "AAPL" in printed
    assert "plotly" in output.read_text(encoding="utf-8")


def test_reports_bad_input_without_a_traceback(capsys):
    assert main(["--tickers", "AAPL", "NOPE"]) == 1
    assert "No prices for: NOPE" in capsys.readouterr().err


def test_rejects_zero_portfolios():
    with pytest.raises(SystemExit):
        main(["--portfolios", "0"])
