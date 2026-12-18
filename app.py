"""
Part E4 — Streamlit care console (offline, no keys, no public URL).

Uses the selected RAG configuration from outputs/rag_choice.json, the input
guard from guards.py, and session history in the sidebar.

How to run:
    streamlit run app.py
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

from guards import guard
from mock_llm import FALLBACK, REFUSAL
from rag import SYSTEM_PROMPT, answer_question, chunk_articles, chunk_windows, embed_texts

ROOT = Path(__file__).resolve().parent


@st.cache_resource
def load_chunk_store():
    """
    Build the chunk store once per process (cached).

    Returns (chunks, vectors, strategy, k, threshold) for the chosen config.
    """
    articles = pd.read_csv(ROOT / "data" / "kb_articles.csv", dtype=str, keep_default_na=False)
    with open(ROOT / "outputs" / "rag_choice.json", encoding="utf-8") as f:
        choice = json.load(f)

    if choice["strategy"] == "article":
        chunks = chunk_articles(articles)
    else:
        chunks = chunk_windows(articles)
    vecs = embed_texts([c["text"] for c in chunks])
    return chunks, vecs, choice["strategy"], int(choice["k"]), float(choice["threshold"])


def main() -> None:
    st.title("Airtel Care Desk Assistant")
    st.caption("Answers only from the fictional help-centre articles. Offline mock LLM.")

    if "history" not in st.session_state:
        st.session_state.history = []

    chunks, vecs, strategy, k, threshold = load_chunk_store()

    question = st.text_input("Ask the care desk", key="question")
    ask = st.button("Ask", key="ask")

    if ask:
        decision = guard(question)
        if decision != "allow":
            st.warning(f"Blocked: {decision}")
            st.session_state.history.append({"question": question, "outcome": f"blocked:{decision}"})
        else:
            answer = answer_question(question, chunks, vecs, k, threshold, system_prompt=SYSTEM_PROMPT)
            if answer in (FALLBACK, REFUSAL):
                st.error(answer)
                st.session_state.history.append({"question": question, "outcome": f"error:{answer}"})
            else:
                st.success(answer)
                st.session_state.history.append({"question": question, "outcome": f"success:{answer}"})

    # Sidebar history
    st.sidebar.markdown("### Question history")
    for i, item in enumerate(st.session_state.history, start=1):
        st.sidebar.markdown(f"**{i}.** {item['question']}")
        st.sidebar.markdown(f"_{item['outcome']}_")
        st.sidebar.divider()


if __name__ == "__main__":
    main()
