"""Legacy Streamlit entry point directing users to the AP Case Review app."""

from __future__ import annotations

import streamlit as st

st.set_page_config(page_title="FinSight AI · AP Case Review", page_icon="◈", layout="wide")
st.title("FinSight AI · AP Case Review")
st.info(
    "The accounts-payable investigation workflow runs in the React application. "
    "Start the backend and web app using the README instructions, then open "
    "http://127.0.0.1:5173/cases."
)
