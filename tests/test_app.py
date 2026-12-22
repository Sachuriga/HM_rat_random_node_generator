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


def number_input(app, label):
    return next(w for w in app.number_input if w.label.startswith(label))


@pytest.mark.parametrize("rat_type, trials, types", [
    ("Ephys (implanted)", 24, {1: 4, 13: 4, 24: 4}),
    ("Non-ephys", 7, {}),
])
def test_custom_trial_count(rat_type, trials, types):
    app = AppTest.from_file(str(APP), default_timeout=30).run()
    app.radio[0].set_value(rat_type).run()
    number_input(app, "Number of trials").set_value(trials).run()
    app.button[0].click().run()
    assert not app.exception and not app.error
    table = app.dataframe[0].value
    assert table.trial.tolist() == list(range(1, trials + 1))
    assert table.trial_type.tolist() == [types.get(t, 1) for t in table.trial]


def test_custom_goal_switch_keeps_selected_goal():
    app = AppTest.from_file(str(APP), default_timeout=30).run()
    app.radio[1].set_value("NGL (New Goal Location)").run()
    app.selectbox[0].set_value("117").run()
    number_input(app, "Number of trials").set_value(20).run()
    assert number_input(app, "Trials on the OLD goal").value == 10
    number_input(app, "Trials on the OLD goal").set_value(8).run()
    app.button[0].click().run()
    assert not app.exception and not app.error
    table = app.dataframe[0].value
    assert table.goal_node_n.tolist() == [117] * 8 + [201] * 12
    assert table.trial_type.tolist() == [4] + [1] * 7 + [5] + [1] * 10 + [4]


def test_too_many_trials_reports_capacity():
    app = AppTest.from_file(str(APP), default_timeout=30).run()
    number_input(app, "Number of trials").set_value(60).run()
    app.button[0].click().run()
    assert not app.exception
    assert "cannot support 60 trials" in app.error[0].value
    assert not app.get("download_button")


def test_probe_needs_two_different_goals():
    app = AppTest.from_file(str(APP), default_timeout=30).run()
    app.radio[1].set_value("PT (Probe Trial)").run()
    app.button[0].click().run()
    assert "must differ" in app.error[0].value
    assert not app.get("download_button")


@pytest.mark.parametrize("chosen_last, expected_last", [("", 3), ("401", 4)])
def test_previous_first_and_last_come_from_pasted_list(chosen_last, expected_last):
    app = AppTest.from_file(str(APP), default_timeout=30).run()
    next(w for w in app.selectbox if "Last Start Node" in w.label).set_value(chosen_last)
    app.text_area[0].set_value("201\n401\n210\n301")
    app.button[0].click().run()
    assert not app.exception and not app.error
    report = " ".join(m.value for m in app.markdown)
    assert f"previous session last island {expected_last}" in report
    assert "previous session first island 2" in report
    caption = next(c.value for c in app.caption if "read from the pasted list" in c.value)
    assert "first = 201" in caption
    assert ("last = 301" in caption) == (chosen_last == "")


def test_goal_switch_trial_avoids_old_goal_island():
    app = AppTest.from_file(str(APP), default_timeout=30).run()
    app.radio[1].set_value("NGL (New Goal Location)").run()
    for _ in range(8):
        app.button[0].click().run()
        assert not app.exception and not app.error
        islands = app.dataframe[0].value.start_island_n.tolist()
        assert islands[15] not in (1, 2, islands[14])  # old goal 118, new goal 201
