"""Smoke test the actual Streamlit dashboard without a browser.

Streamlit's built in AppTest executes the script, catches runtime exceptions,
and allows verification of the five main tabs.
"""
from pathlib import Path
from streamlit.testing.v1 import AppTest


def test_app_renders_default_dashboard():
    script=Path(__file__).resolve().parents[1]/'app.py'
    app=AppTest.from_file(str(script),default_timeout=60).run()
    assert len(app.exception)==0, [str(error) for error in app.exception]
    assert len(app.tabs)==5
    assert len(app.metric)>=8
