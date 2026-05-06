import os
from typing import List, Optional

os.environ.setdefault("USE_TF", "0")

from langchain_community.document_loaders import PyPDFLoader
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import ChatOllama

from rag_base import BaseRAG, RAGResult


class LangChainRAG(BaseRAG):
    def __init__(
        self,
        llm_model: str = "deepseek-r1:latest",
        embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2",
        chunk_size: int = 1000,
        chunk_overlap: int = 200,
        host: Optional[str] = None,
    ):

        self.llm = ChatOllama(model=llm_model, temperature=0.3)
        self.embeddings = HuggingFaceEmbeddings(
            model_name=embedding_model,
            model_kwargs={"device": "cpu"},
        )

        self.documents: Optional[List] = None
        self.vector_store: Optional[FAISS] = None
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def load_and_index(self, document_paths: str | list[str]) -> int:
        if isinstance(document_paths, str):
            paths = [document_paths]
        else:
            paths = document_paths

        if not paths:
            raise ValueError("Передайте хотя бы один путь к PDF в load_and_index().")

        raw_documents = []
        for path in paths:
            print(f"Загрузка документа: {path}")
            if not os.path.exists(path):
                raise FileNotFoundError(f"Файл не найден: {path}")

            loader = PyPDFLoader(path)
            raw_documents.extend(loader.load())

        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size, chunk_overlap=self.chunk_overlap
        )

        documents = text_splitter.split_documents(raw_documents)

        self.vector_store = FAISS.from_documents(documents, self.embeddings)

        return len(documents)

    def query(self, question: str, k: int = 6) -> RAGResult:
        if not self.vector_store:
            raise ValueError("Загрузите документ через load_and_index()")

        retriever = self.vector_store.as_retriever(
            search_type="mmr", search_kwargs={"k": k, "fetch_k": max(20, k * 4)}
        )

        prompt = PromptTemplate(
            template="""Answer using only the context below.
If the context is clearly insufficient, answer exactly: I don't know.
If the context is partially sufficient, provide the best concise answer grounded in it.

Контекст:
{context}

Вопрос:
{question}

Ответ:""",
            input_variables=["context", "question"],
        )

        def format_docs(docs):
            return "\n\n".join(doc.page_content for doc in docs)

        try:
            source_docs = retriever.invoke(question)
        except Exception:
            return RAGResult(
                question=question,
                answer="I don't know",
                source_chunks=[],
                num_retrieved=0,
            )
        context = format_docs(source_docs)
        answer = (prompt | self.llm | StrOutputParser()).invoke(
            {"context": context, "question": question}
        )
        if not answer or not str(answer).strip():
            answer = "I don't know"

        return RAGResult(
            question=question,
            answer=answer,
            source_chunks=[doc.page_content for doc in source_docs],
            num_retrieved=len(source_docs),
        )

    def get_name(self) -> str:
        return "LangChain RAG"
