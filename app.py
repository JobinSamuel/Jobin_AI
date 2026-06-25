import streamlit as st
import os
import tempfile
import re
from dotenv import load_dotenv

from langchain_classic.chains import create_history_aware_retriever, create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_chroma import Chroma
from langchain_community.chat_message_histories import ChatMessageHistory
from langchain_core.chat_history import BaseChatMessageHistory
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_groq import ChatGroq
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader

load_dotenv()

st.set_page_config(
    page_title="Jobin's AI",
    page_icon="✦",
    layout="wide"
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background:
        radial-gradient(circle at top left, rgba(99,102,241,0.28), transparent 35%),
        radial-gradient(circle at top right, rgba(236,72,153,0.18), transparent 30%),
        linear-gradient(135deg, #020617 0%, #0f172a 45%, #111827 100%);
    color: #f8fafc;
}

[data-testid="stSidebar"] {
    background: #0f172a;
    border-right: 1px solid rgba(148, 163, 184, 0.25);
}

[data-testid="stSidebar"] * {
    color: #e5e7eb !important;
}

.hero {
    padding: 34px;
    border-radius: 28px;
    background: linear-gradient(135deg, #312e81, #6d28d9, #be185d);
    box-shadow: 0 30px 80px rgba(0,0,0,0.45);
    border: 1px solid rgba(255,255,255,0.22);
    margin-bottom: 24px;
}

.hero h1 {
    font-size: 54px;
    font-weight: 800;
    margin-bottom: 8px;
    color: #ffffff !important;
}

.hero p {
    font-size: 18px;
    max-width: 900px;
    color: #f1f5f9 !important;
}

.badge {
    display: inline-block;
    padding: 8px 14px;
    border-radius: 999px;
    background: rgba(255,255,255,0.18);
    border: 1px solid rgba(255,255,255,0.3);
    color: #ffffff !important;
    font-size: 13px;
    font-weight: 700;
    margin-bottom: 16px;
}

.stChatMessage {
    background: #ffffff !important;
    color: #111827 !important;
    border-radius: 18px;
    padding: 16px;
    border: 1px solid rgba(226,232,240,0.9);
    box-shadow: 0 8px 24px rgba(0,0,0,0.18);
    margin-bottom: 14px;
}

.stChatMessage * {
    color: #111827 !important;
}

.answer-box {
    background: #ffffff;
    color: #111827 !important;
    border-radius: 18px;
    padding: 22px;
    margin-top: 8px;
    line-height: 1.8;
    box-shadow: 0 10px 30px rgba(0,0,0,0.15);
}

.answer-box * {
    color: #111827 !important;
}

section.main > div {
    padding-bottom: 160px !important;
}

.bottom-composer {
    position: fixed;
    bottom: 24px;
    left: 340px;
    right: 42px;
    z-index: 999;
    background: rgba(15,23,42,0.98);
    border-radius: 24px;
    padding: 12px 16px;
    box-shadow: 0 20px 60px rgba(0,0,0,0.45);
    border: 1px solid rgba(148,163,184,0.35);
}

.bottom-composer [data-testid="column"] {
    display: flex;
    align-items: center;
}

.bottom-composer input {
    background: #ffffff !important;
    color: #111827 !important;
    border-radius: 16px !important;
    border: 1px solid rgba(226,232,240,0.9) !important;
}

.bottom-composer input::placeholder {
    color: #6b7280 !important;
}

div[data-testid="stPopover"] button {
    border-radius: 50% !important;
    height: 46px !important;
    width: 46px !important;
    font-size: 22px !important;
    font-weight: 700 !important;
    background: rgba(255,255,255,0.12) !important;
    color: white !important;
    border: 1px solid rgba(255,255,255,0.35) !important;
}

div[data-testid="stPopover"] button:hover {
    background: linear-gradient(135deg, #6366f1, #a855f7) !important;
    border: 1px solid rgba(255,255,255,0.55) !important;
}

div[data-testid="stFileUploader"] {
    background: rgba(255,255,255,0.06);
    border-radius: 16px;
    padding: 12px;
    border: 1px dashed rgba(255,255,255,0.22);
}

.stButton button {
    height: 46px !important;
    border-radius: 16px !important;
    background: linear-gradient(135deg, #6366f1, #a855f7) !important;
    color: #ffffff !important;
    border: none !important;
    font-weight: 700 !important;
}

.footer {
    text-align:center;
    color:#cbd5e1 !important;
    margin-top:35px;
    padding:18px;
    font-size:14px;
}

@media (max-width: 900px) {
    .bottom-composer {
        left: 20px;
        right: 20px;
        bottom: 18px;
    }
}
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="hero">
    <div class="badge">✦ Unified Intelligence Platform</div>
    <h1>Jobin's AI</h1>
    <p>
        One workspace for conversation, reasoning, research, and document intelligence.
        Upload files when needed, or simply start chatting.
    </p>
</div>
""", unsafe_allow_html=True)

with st.sidebar:
    st.markdown("## ✦ Jobin's AI")
    st.caption("AI workspace with document intelligence")

    api_key = st.text_input(
        "Groq API Key",
        type="password",
        placeholder="Paste your Groq API key"
    )

    st.markdown("### AI Engine")
    st.caption("Powered by OpenAI GPT-OSS 120B")

    st.divider()

    st.markdown("### Capabilities")
    st.markdown("""
    ✓ General AI Conversations  
    ✓ Multi-turn Memory  
    ✓ PDF Understanding  
    ✓ Document Question Answering  
    ✓ Semantic Retrieval  
    ✓ Research Assistance  
    """)

    st.divider()
    st.caption("Built as a portfolio-grade AI Engineering application.")

if not api_key:
    st.warning("Enter your Groq API key from the sidebar to continue.")
    st.stop()

llm = ChatGroq(
    groq_api_key=api_key,
    model_name="openai/gpt-oss-120b",
    temperature=0.3,
    max_tokens=4096
)

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

if "store" not in st.session_state:
    st.session_state.store = {}

if "messages" not in st.session_state:
    st.session_state.messages = []

if "rag_chain_ready" not in st.session_state:
    st.session_state.rag_chain_ready = False

if "processed_files" not in st.session_state:
    st.session_state.processed_files = []

if "pending_user_input" not in st.session_state:
    st.session_state.pending_user_input = None

if "user_input_box" not in st.session_state:
    st.session_state.user_input_box = ""

SESSION_ID = "main_conversation"

def clean_model_output(text):
    if not text:
        return ""

    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE)
    text = text.replace("<think>", "").replace("</think>", "")
    return text.strip()

def submit_message():
    text = st.session_state.user_input_box.strip()

    if text:
        st.session_state.pending_user_input = text
        st.session_state.user_input_box = ""

def get_session_history(session: str) -> BaseChatMessageHistory:
    if session not in st.session_state.store:
        st.session_state.store[session] = ChatMessageHistory()
    return st.session_state.store[session]

general_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        """
        You are Jobin's AI.

        Return only the final answer.
        Do not show hidden reasoning.
        Do not include thinking steps or <think> tags.

        Your responses should be accurate, direct, professional, and insightful.

        Adapt your depth based on the user's question.

        For simple questions:
        Give concise answers.

        For technical questions:
        Explain concepts clearly using practical examples.

        For comparisons:
        Highlight tradeoffs and recommendations.

        For research questions:
        Structure answers logically with key takeaways.

        Avoid generic filler.
        Avoid repeating the question.
        Prioritize clarity and usefulness.
        Make sure you are not giving generic answers to the users questions.
        """
    ),
    MessagesPlaceholder("chat_history"),
    ("human", "{input}")
])

general_chain = general_prompt | llm

def build_rag_chain(uploaded_files):
    documents = []

    for uploaded_file in uploaded_files:
        temp_path = None

        try:
            with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as temp_file:
                temp_file.write(uploaded_file.getvalue())
                temp_path = temp_file.name

            loader = PyPDFLoader(temp_path)
            documents.extend(loader.load())

        finally:
            if temp_path and os.path.exists(temp_path):
                os.remove(temp_path)

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=3500,
        chunk_overlap=400
    )

    splits = text_splitter.split_documents(documents)

    vectorstore = Chroma.from_documents(
        documents=splits,
        embedding=embeddings
    )

    retriever = vectorstore.as_retriever(
        search_kwargs={"k": 4}
    )

    contextualize_q_system_prompt = (
        "Rewrite the latest user question into a standalone question only if it depends on chat history. "
        "Keep it short and preserve the original meaning. "
        "Do not answer the question. "
        "Do not include thinking steps or <think> tags. "
        "If it is already clear, return it unchanged."
    )

    contextualize_q_prompt = ChatPromptTemplate.from_messages([
        ("system", contextualize_q_system_prompt),
        MessagesPlaceholder("chat_history"),
        ("human", "{input}")
    ])

    history_aware_retriever = create_history_aware_retriever(
        llm,
        retriever,
        contextualize_q_prompt
    )

    system_prompt = """
    You are Jobin's AI, a document intelligence assistant.

    Return only the final answer.
    Do not show hidden reasoning.
    Do not include thinking steps or <think> tags.

    Use the retrieved document context as your primary source.

    Guidelines:
    - Answer directly.
    - Be precise.
    - Stay grounded in the document.
    - Summarize complex information clearly.
    - Highlight important findings when relevant.
    - Do not invent information.
    - If information is unavailable, explicitly state that it was not found in the uploaded documents.
    - Focus on delivering the most useful answer rather than the longest answer.

    Retrieved Context:
    {context}
    """

    qa_prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        MessagesPlaceholder("chat_history"),
        ("human", "{input}")
    ])

    question_answer_chain = create_stuff_documents_chain(
        llm,
        qa_prompt
    )

    rag_chain = create_retrieval_chain(
        history_aware_retriever,
        question_answer_chain
    )

    return RunnableWithMessageHistory(
        rag_chain,
        get_session_history,
        input_messages_key="input",
        history_messages_key="chat_history",
        output_messages_key="answer"
    )

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        if message["role"] == "assistant":
            st.markdown(
                f"""
                <div class="answer-box">
                    {message["content"]}
                </div>
                """,
                unsafe_allow_html=True
            )
        else:
            st.markdown(message["content"])

st.markdown('<div class="bottom-composer">', unsafe_allow_html=True)

attach_col, input_col, send_col = st.columns([0.7, 8, 1])

with attach_col:
    with st.popover("📎", use_container_width=True):
        uploaded_files = st.file_uploader(
            "Attach PDF files",
            type="pdf",
            accept_multiple_files=True
        )

with input_col:
    st.text_input(
        label="Message",
        placeholder="Message Jobin's AI...",
        key="user_input_box",
        label_visibility="collapsed",
        on_change=submit_message
    )

with send_col:
    st.button("➤", use_container_width=True, on_click=submit_message)

st.markdown("</div>", unsafe_allow_html=True)

if uploaded_files:
    current_files = [file.name for file in uploaded_files]

    if current_files != st.session_state.processed_files:
        with st.spinner("Reading attached PDFs and preparing document intelligence..."):
            st.session_state.conversational_rag_chain = build_rag_chain(uploaded_files)
            st.session_state.rag_chain_ready = True
            st.session_state.processed_files = current_files

        st.toast(
            f"{len(current_files)} file(s) attached",
            icon="📎"
        )

user_input = st.session_state.pending_user_input

if user_input:
    st.session_state.pending_user_input = None

    st.session_state.messages.append(
        {"role": "user", "content": user_input}
    )

    with st.chat_message("user"):
        st.markdown(user_input)

    with st.chat_message("assistant"):
        with st.spinner("Generating response..."):
            try:
                if st.session_state.rag_chain_ready:
                    response = st.session_state.conversational_rag_chain.invoke(
                        {"input": user_input},
                        config={"configurable": {"session_id": SESSION_ID}}
                    )

                    answer = clean_model_output(response["answer"])

                else:
                    session_history = get_session_history(SESSION_ID)

                    response = general_chain.invoke({
                        "input": user_input,
                        "chat_history": session_history.messages
                    })

                    answer = clean_model_output(response.content)

                    session_history.add_user_message(user_input)
                    session_history.add_ai_message(answer)

                st.markdown(
                    f"""
                    <div class="answer-box">
                        {answer}
                    </div>
                    """,
                    unsafe_allow_html=True
                )

            except Exception as e:
                answer = f"Something went wrong while generating the response: {str(e)}"
                st.error(answer)

    st.session_state.messages.append(
        {"role": "assistant", "content": answer}
    )

    st.rerun()

st.markdown("""
<div class="footer">
    Jobin's AI · Conversation · Reasoning · Research · Document Intelligence
</div>
""", unsafe_allow_html=True)