"""Exercise the same reading in two real Streamlit tabs with outbound connections blocked."""
import socket
import sys
from unittest.mock import patch

from check_tabs import AppTest, ROOT, check

sys.path.insert(0, str(ROOT))


def main():
    calls = []

    def block(*args, **kwargs):
        calls.append("outbound")
        raise OSError("offline")

    with patch.object(socket.socket, "connect", block), patch.object(socket, "getaddrinfo", block):
        app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=90)
        app.session_state["main_tabs"] = "Word Explorer"
        app.session_state["offline_mode"] = True
        app.session_state["lookup"] = "record"
        app.run()
        check(app)
        widget = app.selectbox(key="reading_record_en-US")
        first = app.session_state["selected_reading"]
        assert len(widget.options) >= 2
        for option in widget.options[1:]:
            app.selectbox(key="reading_record_en-US").select(option).run()
            check(app)
            current = app.session_state["selected_reading"]
            if current.stress.index(1) != first.stress.index(1):
                break
        assert current.stress.index(1) != first.stress.index(1)
        app.session_state["spk_target"] = "record"
        app.session_state["main_tabs"] = "Speak & Check"
        app.run()
        check(app)
        assert any(current.ipa_word in x.value for x in app.markdown)
        assert not calls
        print("Selected reading persisted across tabs offline.", first.stress, current.stress)


if __name__ == "__main__":
    main()
