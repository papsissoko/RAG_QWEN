import streamlit as st
import torch

from LLM.llm_model import Qwen
from Retrieval.search import search
from Conversational_query.conv_model import conv_model

st.set_page_config(page_title="Qwen RAG", page_icon="📚", layout="centered")

device = "cuda" if torch.cuda.is_available() else "cpu"

st.markdown(
    """
    <style>
    footer {visibility: hidden;}
    .block-container {max-width: 820px; padding-top: 2.5rem; padding-bottom: 6rem;}

    .app-title {
        font-size: 2.3rem; font-weight: 700; line-height: 1.2; margin-bottom: 0;
        background: linear-gradient(90deg, #4F8BF9, #9B6BFF);
        -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    }
    .app-subtitle {opacity: .65; margin: .2rem 0 1.8rem 0;}

    [data-testid="stChatMessage"] {
        border-radius: 14px;
        padding: .9rem 1.1rem;
        border: 1px solid rgba(128, 128, 128, .2);
        background: rgba(128, 128, 128, .06);
    }

    .device-badge {
        position: fixed; left: 12px; bottom: 10px; z-index: 1000000;
        font-family: monospace; font-size: .75rem; opacity: .75;
        padding: 3px 9px; border-radius: 6px;
        background: rgba(128, 128, 128, .18);
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Loading models...")
def get_qwen():
    q = Qwen()
    q.model.to(device)
    print(q.model.device)
    return q


@st.cache_resource(show_spinner=False)
def get_conv_model():
    return conv_model()


model = get_qwen()
model.model.to(device)
ref_model = get_conv_model()

if "messages" not in st.session_state:
    st.session_state.messages = []


def render_message(msg: dict):
    avatar = "🧑" if msg["role"] == "user" else "📚"
    with st.chat_message(msg["role"], avatar=avatar):
        st.markdown(msg["content"])
        if msg.get("reformulated"):
            st.caption(f"Reformulated as: {msg['reformulated']}")
        if msg.get("sources"):
            with st.expander("Sources"):
                st.text(msg["sources"])


with st.sidebar:
    st.header("Qwen RAG")
    st.caption("Question answering over Miniwipedia")
    if st.button("Clear conversation", use_container_width=True):
        st.session_state.messages = []
        st.rerun()


st.markdown('<div class="app-title">Qwen RAG</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="app-subtitle">Ask a question, answers are grounded in Miniwipedia.</div>',
    unsafe_allow_html=True,
)

if not st.session_state.messages:
    st.info("Ask your first question below.", icon="💬")

for msg in st.session_state.messages:
    render_message(msg)

if prompt := st.chat_input("Write your question here..."):
    user_msg = {"role": "user", "content": prompt}
    st.session_state.messages.append(user_msg)
    render_message(user_msg)

    with st.spinner("Searching and generating..."):
        # reformulated = ref_model.reformulate(prompt)
        chunks = search(prompt)
        answer = model.generate(context=chunks, question=prompt)

    sources = chunks if isinstance(chunks, str) else "\n\n".join(map(str, chunks))
    assistant_msg = {
        "role": "assistant",
        "content": answer,
        # "reformulated": reformulated,
        "sources": sources,
    }
    st.session_state.messages.append(assistant_msg)
    render_message(assistant_msg)


st.markdown(
    f'<div class="device-badge">device : {device}</div>',
    unsafe_allow_html=True,
)
