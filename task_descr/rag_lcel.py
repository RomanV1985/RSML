"""
Задание 2 (со *): RAG через LCEL — LangChain Expression Language.

Перепишите пайплайн используя синтаксис pipe-оператора |.
Заполните все TODO-блоки.

Документация LCEL: https://python.langchain.com/docs/expression_language/
"""

import os

os.environ.setdefault("USE_TF", "0")

from langchain_core.runnables import RunnablePassthrough, RunnableLambda
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from rag_base import BaseRAG, RAGResult
from langchain_ollama import ChatOllama


class LCELChainRAG(BaseRAG):


    def __init__(
        self,
        llm_model: str = "deepseek-r1:latest",
        embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2",
        chunk_size: int = 1000,
        chunk_overlap: int = 200,
    ) -> None:
        self.embedding_model = embedding_model
        self.llm_model = llm_model
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

        self.llm = ChatOllama(model=llm_model, temperature=0.0)
        self.embeddings = HuggingFaceEmbeddings(
            model_name=embedding_model,
            model_kwargs={"device": "cpu"},
        )

        self.vectorstore = None
        self.retriever = None
        self.answer_chain = None
        self.chain = None
        self.custom_step = None

    def load_and_index(self, pdf_paths: list[str]) -> int:
        if not pdf_paths:
            raise ValueError("Передайте хотя бы один путь к PDF в load_and_index().")

        raw_documents = []
        for path in pdf_paths:
            print(f"Загрузка документа: {path}")
            if not os.path.exists(path):
                raise FileNotFoundError(f"Файл не найден: {path}")

            loader = PyPDFLoader(path)
            raw_documents.extend(loader.load())

        from langchain_text_splitters import RecursiveCharacterTextSplitter

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
        )
        chunks = splitter.split_documents(raw_documents)

        self.vectorstore = FAISS.from_documents(chunks, self.embeddings)
        self.retriever = self.vectorstore.as_retriever(
            search_type="mmr",
            search_kwargs={"k": 6, "fetch_k": 24},
        )

        def format_docs(docs):
            return "\n\n".join(doc.page_content for doc in docs)

        prompt = ChatPromptTemplate.from_template(
            """Answer using only the context below.
If the context is clearly insufficient, answer exactly: I don't know.
If the context is partially sufficient, provide the best concise answer grounded in it.

Контекст:
{context}

Вопрос:
{question}

Ответ:"""
        )

        self.answer_chain = prompt | self.llm | StrOutputParser()
        self.chain = {
            "context": self.retriever | RunnableLambda(format_docs),
            "question": RunnablePassthrough(),
        } | self.answer_chain

        return len(chunks)

    def query(self, question: str, k: int = 6) -> RAGResult:
        if self.chain is None or self.vectorstore is None:
            raise RuntimeError("Вызовите load_and_index() перед query()")

        retriever = self.vectorstore.as_retriever(
            search_type="mmr",
            search_kwargs={"k": k, "fetch_k": max(20, k * 4)},
        )

        try:
            source_docs = retriever.invoke(question)
        except Exception:
            return RAGResult(
                question=question,
                answer="I don't know",
                source_chunks=[],
                num_retrieved=0,
            )

        def format_docs(docs):
            return "\n\n".join(doc.page_content for doc in docs)

        run_chain = self.answer_chain
        if self.custom_step is not None:
            run_chain = run_chain | self.custom_step
        answer = run_chain.invoke({"context": format_docs(source_docs), "question": question})

        if not answer or not str(answer).strip():
            answer = "I don't know"

        return RAGResult(
            question=question,
            answer=answer,
            source_chunks=[doc.page_content for doc in source_docs],
            num_retrieved=len(source_docs),
        )

    def stream(self, question: str):
        if self.chain is None:
            raise RuntimeError("Вызовите load_and_index() перед stream()")
        yield from self.chain.stream(question)

    def add_custom_step(self) -> None:

        if self.chain is None:
            raise RuntimeError("Вызовите load_and_index() перед add_custom_step()")

        cleaner = RunnableLambda(
            lambda text: text.replace("<think>", "").replace("</think>", "").strip()
        )
        self.custom_step = cleaner
        self.chain = self.chain | cleaner

    def get_name(self) -> str:
        return "LCEL Chain RAG"
