"""Streamlit front-end. Run:  streamlit run ui/streamlit_app.py"""
import os

import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://localhost:8000")

st.set_page_config(page_title="DocuMind", page_icon="📄", layout="wide")
st.title("📄 DocuMind")
st.caption("Ask questions about your research papers. Every answer cites the exact passages it came from.")


def api(method: str, path: str, **kwargs):
    try:
        r = requests.request(method, f"{API_URL}{path}", timeout=180, **kwargs)
    except requests.ConnectionError:
        st.error(f"Cannot reach the API at {API_URL}. Start it with: uvicorn app.main:app")
        st.stop()
    return r


# ---------------- sidebar: library ----------------
with st.sidebar:
    st.header("Paper library")
    uploads = st.file_uploader("Upload PDFs", type=["pdf"], accept_multiple_files=True)
    if uploads and st.button("Index uploaded papers", type="primary"):
        for f in uploads:
            with st.spinner(f"Indexing {f.name}..."):
                r = api("POST", "/upload", files={"file": (f.name, f.getvalue(), "application/pdf")})
            if r.ok:
                st.success(f"{f.name}: {r.json()['chunks']} chunks")
            else:
                st.error(f"{f.name}: {r.json().get('detail', r.text)}")

    docs = api("GET", "/documents").json()
    selected = []
    if docs:
        st.subheader("Indexed")
        for d in docs:
            c1, c2 = st.columns([5, 1])
            if c1.checkbox(f"{d['name']} ({d['chunks']})", value=True, key=f"sel_{d['name']}"):
                selected.append(d["name"])
            if c2.button("🗑", key=f"del_{d['name']}", help="Remove"):
                api("DELETE", f"/documents/{d['name']}")
                st.rerun()
    else:
        st.info("No papers indexed yet.")

    top_k = st.slider("Passages retrieved (top-k)", 1, 10, 5)
    if st.button("Clear chat"):
        st.session_state.history = []
        st.rerun()

# ---------------- chat ----------------
if "history" not in st.session_state:
    st.session_state.history = []


def render_citations(cites):
    if not cites:
        return
    st.markdown("**Sources**")
    for c in cites:
        with st.expander(f"[{c['id']}] {c['document']} - page {c['page']}  (similarity {c['score']:.2f})"):
            st.write(c["text"])


for msg in st.session_state.history:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        render_citations(msg.get("citations"))

question = st.chat_input("Ask about your papers...")
if question:
    st.session_state.history.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        if not selected:
            st.warning("Select at least one indexed paper in the sidebar.")
        else:
            with st.spinner("Searching papers..."):
                r = api("POST", "/ask", json={"question": question, "top_k": top_k, "documents": selected})
            if r.ok:
                data = r.json()
                st.markdown(data["answer"])
                render_citations(data["citations"])
                st.session_state.history.append(
                    {"role": "assistant", "content": data["answer"], "citations": data["citations"]}
                )
            else:
                st.error(r.json().get("detail", r.text))
