from pathlib import Path

import pytest

AppTest = pytest.importorskip("streamlit.testing.v1").AppTest
APP = Path(__file__).resolve().parents[1] / "app.py"


@pytest.mark.parametrize("rat_type, trials", [("Ephys (implanted)", 30), ("Non-ephys", 20)])
@pytest.mark.parametrize("session", ["Normal", "NGL (New Goal Location)", "PT (Probe Trial)"])
def test_generate_without_upload(tmp_path, monkeypatch, rat_type, trials, session):
    monkeypatch.chdir(tmp_path)
    app = AppTest.from_file(str(APP), default_timeout=30).run()
    assert not app.exception
    assert "96 nodes" in app.sidebar.caption[0].value
    app.radio[0].set_value(rat_type)
    app.radio[1].set_value(session).run()
    if session.startswith("PT"):
        app.selectbox[1].set_value("201")
    app.button[0].click().run()
    assert not app.exception and not app.error
    table = app.dataframe[0].value
    assert table.shape == (trials, 21)
    if trials == 30 and session.startswith("NGL"):
        assert table.goal_node_n.tolist() == [118] * 15 + [201] * 15
    assert len(app.get("download_button")) == 3


def test_unknown_history_blocks_generation():
    app = AppTest.from_file(str(APP), default_timeout=30).run()
    app.text_area[0].set_value("101\n999")
    app.button[0].click().run()
    assert not app.exception
    assert "999" in app.error[0].value
    assert not app.get("download_button")
