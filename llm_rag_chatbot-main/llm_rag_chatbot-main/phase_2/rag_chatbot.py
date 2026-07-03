import os
from pathlib import Path

from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain_chroma import Chroma
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_openai import OpenAIEmbeddings

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent.parent
PERSIST_DIRECTORY = str(BASE_DIR / "chroma_db")

# TODO: build_vector_db.ipynb 파일의 COLLECTION_NAME과 동일하게 설정해야 합니다.
COLLECTION_NAME = "maplestory_boss_tier"

# TODO: rag_chatbot_test.ipynb 파일의 3번 셀과 같은 프롬프트를 사용합니다.
PROMPT = ChatPromptTemplate.from_messages([
    ("system",
        "당신은 메이플스토리 보스 공략 전문가입니다. "
        "제공된 context(보스 티어표 데이터)만을 근거로 답변하세요. "
        "context에 없는 보스나 정보에 대해서는 '해당 정보는 티어표에 포함되어 있지 않습니다'라고 답변하세요. "
        "답변 시 보스 이름은 정식 명칭을 사용하고, 난이도(이지/노말/하드/카오스/익스트림)를 명확히 구분하세요. "
        "티어, 입장 조건, 권장 스펙, 드랍 아이템 등은 구조적으로 정리해서 답변하세요. "
        "비교 질문에는 표 형태로 정리해주세요."),
    ("human", """
    아래 context만 참고하여 질문에 답변해주세요.

    Context:
    {context}

    Question:
    {question}
    """)
])


def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)


_vector_store = None
_retriever = None
_chain = None


def _build():
    global _vector_store, _retriever, _chain

    embedding_model = OpenAIEmbeddings(model="text-embedding-3-small")

    _vector_store = Chroma(
        collection_name=COLLECTION_NAME,
        persist_directory=PERSIST_DIRECTORY,
        embedding_function=embedding_model,
    )

    _retriever = _vector_store.as_retriever(
        search_type="similarity",
        search_kwargs={"k": 3}
    )

    model = init_chat_model("openai:gpt-4.1-mini")
    output_parser = StrOutputParser()

    _chain = (
        {"context": _retriever | format_docs, "question": RunnablePassthrough()}
        | PROMPT
        | model
        | output_parser
    )


def ask(question: str) -> dict:
    if _chain is None:
        _build()

    source_docs = _retriever.invoke(question)
    answer = _chain.invoke(question)
    sources = [
        {"page": doc.metadata.get("page_label"), "content": doc.page_content}
        for doc in source_docs
    ]
    return {"answer": answer, "sources": sources}
