"""Entry point for Streamlit Community Cloud. It starts the demo services and then shows the dashboard."""

import runpy
import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.hosted import DemoError, HostedDemo  # noqa: E402


@st.cache_resource(show_spinner=False)
def hosted_demo() -> HostedDemo:
    return HostedDemo(ROOT)


try:
    with st.spinner("Starting MachineGuard AI. The model is trained first, which can take a few minutes."):
        hosted_demo().ensure()
except DemoError:
    st.error("The demo could not start. Please reload the page in a minute.")
    st.stop()

runpy.run_path(str(Path(__file__).with_name("app.py").resolve()), run_name="__main__")
