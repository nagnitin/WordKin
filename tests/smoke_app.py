"""Runs app.py against a fake `streamlit` to catch crashes without a browser.

    python tests/smoke_app.py
Real Streamlit behaviour still needs one manual look: streamlit run app.py
"""
import runpy
import sys
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LOG = []
OVERRIDES = {"lookup": "illustrative", "fam_base": "remedy", "runcmp": True, "rundisc": True, "consent": True, "savelog": True}


class Stub:
    def __init__(self, name="st"):
        self._name = name

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def _log(self, kind, *a):
        LOG.append((kind, a[:1]))

    # widgets return their default
    def text_input(self, label, value="", **k):
        return OVERRIDES.get(k.get("key"), st.session_state.get(k.get("key"), value))

    def number_input(self, label, min_value=None, max_value=None, value=None, *a, **k):
        if value is None and a:
            value = a[0]
        return value if value is not None else min_value

    def slider(self, label, lo, hi, val, *a, **k):
        return val

    def file_uploader(self, label, *a, **k):
        if k.get("key") != "wavup":
            return None
        sys.path.insert(0, str(ROOT / "tests"))
        from test_new import synth_word, to_wav

        class F:
            def getvalue(self):
                return to_wav(synth_word(2, 5))
        return F()

    def multiselect(self, label, options, default=None, **k):
        return list(default if default is not None else [])

    def selectbox(self, label, options, **k):
        return list(options)[0]

    def checkbox(self, label, value=False, **k):
        return OVERRIDES.get(k.get("key"), value)

    def button(self, *a, **k):
        return OVERRIDES.get(k.get("key"), False)

    def radio(self, label, options, **k):
        return list(options)[0]

    def data_editor(self, data, *a, **k):
        return data

    def empty(self, *a, **k):
        return Stub("empty")

    def container(self, *a, **k):
        return Stub()

    def columns(self, spec, **k):
        n = spec if isinstance(spec, int) else len(spec)
        return [Stub() for _ in range(n)]

    def tabs(self, labels, **k):
        return [Stub(f"tab:{lbl}") for lbl in labels]

    def altair_chart(self, chart, use_container_width=False, width=None, **k):
        LOG.append(("altair_chart", ()))
        return None

    def spinner(self, *a, **k):
        return Stub()

    def expander(self, *a, **k):
        return Stub()

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)

        def f(*a, **k):
            LOG.append((name, a[:1]))
            return None
        return f


st = Stub()
st.session_state = {}
st.column_config = Stub("cc")
st.sidebar = Stub("sidebar")
st.cache_resource = lambda f=None, **k: (f if f else (lambda g: g))
st.cache_data = lambda f=None, **k: (f if f else (lambda g: g))
st.set_page_config = lambda **k: None
mod = types.ModuleType("streamlit")
for n in dir(st):
    if not n.startswith("__"):
        setattr(mod, n, getattr(st, n))
mod.sidebar = st.sidebar
mod.session_state = st.session_state
mod.column_config = st.column_config
mod.cache_resource = st.cache_resource
mod.cache_data = st.cache_data
mod.set_page_config = st.set_page_config
mod.__getattr__ = lambda name: getattr(st, name)
sys.modules["streamlit"] = mod

runpy.run_path(str(ROOT / "app.py"), run_name="__main__")
errors = [
    x for x in LOG
    if x[0] == "error" or (x[0] == "markdown" and "Something went wrong in this tab" in str(x[1][0]))
]
print(f"app ran; {len(LOG)} UI calls; {len(errors)} error messages")
for e in errors:
    print("  ERROR:", e)
sys.exit(1 if errors else 0)
