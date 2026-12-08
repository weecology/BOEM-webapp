"""Shared sidebar navigation.

The app hides Streamlit's automatic multipage nav (see .streamlit/config.toml
-> [client] showSidebarNavigation = false) and renders this grouped nav instead:

- Public: the landing page (project summary, progress, model performance).
  No login required.
- Internal tools: every page that lets you filter, browse or download the
  data. Each of these pages calls utils.auth.require_login() itself — this
  module only renders links, it doesn't gate anything.

Call render_sidebar_nav() near the top of every page (main.py and each file
in app/pages/).
"""
import streamlit as st

from utils.auth import is_authenticated

# (path relative to app/main.py, label, icon)
PUBLIC_PAGES = [
    ("main.py", "Overview", "🌊"),
]

INTERNAL_PAGES = [
    ("pages/Observations.py", "Observations Map", "🗺️"),
    ("pages/Analysis.py", "Species Analysis", "📊"),
    ("pages/Image_viewer.py", "Predictions Viewer", "🖼️"),
    ("pages/Flight_Reports.py", "Flight Reports", "📄"),
    ("pages/Flight_Videos.py", "Flight Videos", "🎥"),
    ("pages/Model_Development.py", "Model Development", "🧪"),
    ("pages/Bulk_Labeling.py", "Bulk Labeling", "🏷️"),
]


def render_sidebar_nav():
    """Render the grouped page-link nav in the sidebar."""
    with st.sidebar:
        st.caption("Public")
        for path, label, icon in PUBLIC_PAGES:
            st.page_link(path, label=label, icon=icon)

        st.divider()
        st.caption("Internal tools" if is_authenticated() else "Internal tools · 🔒 login required")
        for path, label, icon in INTERNAL_PAGES:
            st.page_link(path, label=label, icon=icon)

        st.divider()
