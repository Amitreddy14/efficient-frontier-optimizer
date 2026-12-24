"""Run the real Streamlit script without a browser."""

from streamlit.testing.v1 import AppTest


def run_app() -> AppTest:
    return AppTest.from_file("../streamlit_app.py", default_timeout=60).run()


def test_app_renders_with_defaults():
    app = run_app()
    assert not app.exception
    assert not app.error
    assert app.metric[0].label == "Max Sharpe ratio"
    assert app.metric[0].value == "0.80"


def test_app_explains_a_bad_choice():
    app = run_app()
    app.multiselect[0].set_value(["AAPL"]).run()
    assert not app.exception
    assert "at least two" in app.error[0].value
