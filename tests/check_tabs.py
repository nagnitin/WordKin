"""Run each Streamlit tab with real widgets and exercise the saved corpus."""
from pathlib import Path
from time import monotonic
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]


def check(app):
    assert not app.exception, app.exception
    assert not app.error, app.error
    assert not any("Something went wrong in this tab" in m.value for m in app.markdown), app.code


def main():
    labels = ["Home", "Word Explorer", "Build a Word", "Compare Models",
              "Lexical Conservatism Prediction Test", "Pattern Finder", "Speak & Check"]
    for label in labels:
        start = monotonic()
        app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=90)
        app.session_state["main_tabs"] = label
        app.run()
        check(app)
        if label == "Home":
            assert app.get("download_button")
        if label == labels[4] and (ROOT / "data" / "disagreement_dataset.json").exists():
            assert any("wk-phones" in m.value for m in app.markdown)
            choices = app.selectbox(key="cons_pick_w").options
            assert choices
            app.selectbox(key="cons_pick_w").select(choices[-1]).run()
            check(app)
            app.text_input(key="cons_search").set_value("adore").run()
            check(app)
            assert "adorable" in app.selectbox(key="cons_pick_w").options
        print(f"{label} OK in {monotonic() - start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
