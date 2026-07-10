import streamlit as st
from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain_tavily import TavilySearch

load_dotenv()

# -----------------------------
# Agent
# -----------------------------
search_tool = TavilySearch(max_results=3)

agent = create_agent(
    model="groq:openai/gpt-oss-120b",
    tools=[search_tool],
    system_prompt="You are a funny chatbot. Use search whenever current information is needed.",
)

# -----------------------------
# Store chat sessions
# -----------------------------
if "sessions" not in st.session_state:
    st.session_state.sessions = {}

# -----------------------------
# Chat Function
# -----------------------------
def chat(session_id, user_message):
    sessions = st.session_state.sessions

    if session_id not in sessions:
        sessions[session_id] = []

    messages = sessions[session_id]

    messages.append(
        {
            "role": "user",
            "content": user_message
        }
    )

    result = agent.invoke({"messages": messages})

    reply = result["messages"][-1].content

    messages.append(
        {
            "role": "assistant",
            "content": reply
        }
    )

    return reply

# -----------------------------
# Sidebar
# -----------------------------
st.sidebar.title("💬 Chat Sessions")

session_id = st.sidebar.text_input(
    "Session ID",
    value="default"
)

if session_id not in st.session_state.sessions:
    st.session_state.sessions[session_id] = []

# Clear chat
if st.sidebar.button("🗑 Clear Current Chat"):
    st.session_state.sessions[session_id] = []
    st.rerun()

# -----------------------------
# Main UI
# -----------------------------
st.title("🤖 AI Chatbot")
st.caption("Powered by Groq + Tavily Search")

# Display previous messages
for msg in st.session_state.sessions[session_id]:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# Chat input
prompt = st.chat_input("Type your message...")

if prompt:

    with st.chat_message("user"):
        st.markdown(prompt)

    with st.spinner("Thinking..."):
        reply = chat(session_id, prompt)

    with st.chat_message("assistant"):
        st.markdown(reply)

    st.rerun()