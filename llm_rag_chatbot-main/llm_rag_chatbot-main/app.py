import streamlit as st
from dotenv import load_dotenv

from phase_2.rag_chatbot import ask

load_dotenv()

# TODO: Streamlit 구성을 수정할 수 있습니다. (바이브코딩)
st.set_page_config(page_title="메이플스토리 보스 티어표", page_icon="🍁")

st.title("메이플스토리 보스 티어표")
st.caption("『메이플스토리/보스 몬스터/보스 티어』 사례집 기반 RAG 챗봇입니다.")

if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message["role"] == "assistant" and message.get("sources"):
            with st.expander("참조 문서"):
                for src in message["sources"]:
                    st.markdown(f"- **{src['page']}p**: {src['content']}")

user_input = st.chat_input("보스 티어 관련 궁금한 점을 물어보세요.")

if user_input:
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    with st.chat_message("assistant"):
        with st.spinner("답변을 생성하는 중..."):
            result = ask(user_input)
        st.markdown(result["answer"])
        if result["sources"]:
            with st.expander("참조 문서"):
                for src in result["sources"]:
                    st.markdown(f"- **{src['page']}p**: {src['content']}")

    st.session_state.messages.append({
        "role": "assistant",
        "content": result["answer"],
        "sources": result["sources"],
    })
