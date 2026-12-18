import io
from pathlib import Path
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

APP = Path(__file__).resolve().parents[1] / "app.py"


def test_demo_renders_counts_tables_and_two_charts():
    app = AppTest.from_file(APP, default_timeout=20).run()
    assert not app.exception
    assert len(app.metric) == 6
    assert [app.metric[0].value, app.metric[3].value] == ["200", "240"]
    assert len(app.get("vega_lite_chart")) == 2
    app.slider[0].set_value(50).run()
    assert not app.exception
    app.radio[0].set_value("Загрузить свои CSV").run()
    assert not app.exception
    assert len(app.metric) == 0


def test_uploaded_csvs_are_analyzed_and_invalid_rows_reported():
    app = AppTest.from_file(APP, default_timeout=20).run()
    app.radio[0].set_value("Загрузить свои CSV")
    with patch("streamlit.file_uploader", side_effect=[
        io.BytesIO(b"prediction,y_true\n10,11\n20,19\nbad,10\n"),
        io.BytesIO(b"prediction\n30\n40\n"),
    ]):
        app.run()
    assert not app.exception
    assert [app.metric[0].value, app.metric[3].value] == ["2", "2"]
    assert len(app.warning) == 1
    assert len(app.get("vega_lite_chart")) == 2


def test_empty_upload_has_helpful_error():
    app = AppTest.from_file(APP, default_timeout=20).run()
    app.radio[0].set_value("Загрузить свои CSV")
    with patch("streamlit.file_uploader", side_effect=[io.BytesIO(b""), None]):
        app.run()
    assert not app.exception
    assert len(app.error) == 1
    assert len(app.metric) == 0
