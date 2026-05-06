"""
Задание 1 (базовое): RAG средствами LangChain.

Заполните все TODO-блоки. Импорт pipeline запрещён.
"""

# TODO: раскомментируйте нужные импорты
# from langchain_community.document_loaders import PyPDFLoader
# from langchain.text_splitter import RecursiveCharacterTextSplitter
# from langchain_community.vectorstores import FAISS
# from langchain_community.embeddings import HuggingFaceEmbeddings
# from langchain_openai import OpenAIEmbeddings, ChatOpenAI
# from langchain.chains import RetrievalQA
# from langchain.prompts import PromptTemplate

from rag_base import BaseRAG, RAGResult


class LangChainRAG(BaseRAG):
    """RAG на LangChain: загрузка → чанкинг → FAISS → RetrievalQA."""

    def __init__(
        self,
        embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2",
        llm_model: str = "gpt-4o-mini",
        chunk_size: int = 1000,
        chunk_overlap: int = 200,
    ) -> None:
        self.embedding_model = embedding_model
        self.llm_model = llm_model
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

        # TODO: инициализируйте embeddings и llm
        # self.embeddings = HuggingFaceEmbeddings(model_name=embedding_model)
        # self.llm = ChatOpenAI(model=llm_model, temperature=0)
        self.embeddings = None
        self.llm = None

        self.vectorstore = None
        self.qa_chain = None

    def load_and_index(self, pdf_paths: list[str]) -> int:
        """Загрузить PDF-файлы и построить FAISS-индекс."""
        all_docs = []

        for path in pdf_paths:
            # TODO: загрузите каждый PDF через PyPDFLoader
            # loader = PyPDFLoader(path)
            # docs = loader.load()
            # all_docs.extend(docs)
            raise NotImplementedError("TODO: загрузите PDF через PyPDFLoader")

        # TODO: разбейте all_docs на чанки через RecursiveCharacterTextSplitter
        # splitter = RecursiveCharacterTextSplitter(
        #     chunk_size=self.chunk_size,
        #     chunk_overlap=self.chunk_overlap,
        # )
        # chunks = splitter.split_documents(all_docs)
        raise NotImplementedError("TODO: разбейте документы на чанки")

        # TODO: создайте FAISS vectorstore из чанков и сохраните в self.vectorstore
        # self.vectorstore = FAISS.from_documents(chunks, self.embeddings)
        raise NotImplementedError("TODO: создайте FAISS vectorstore")

        # TODO: создайте retriever и QA-цепочку с промптом.
        # Промпт должен инструктировать модель отвечать ТОЛЬКО из контекста
        # и явно говорить "I don't know" если ответа нет в документах.
        #
        # prompt = PromptTemplate.from_template("""...""")
        # retriever = self.vectorstore.as_retriever(search_kwargs={"k": 4})
        # self.qa_chain = RetrievalQA.from_chain_type(
        #     llm=self.llm,
        #     retriever=retriever,
        #     chain_type_kwargs={"prompt": prompt},
        #     return_source_documents=True,
        # )
        raise NotImplementedError("TODO: создайте QA-цепочку")

        return len(chunks)  # noqa: unreachable

    def query(self, question: str, k: int = 4) -> RAGResult:
        """Ответить на вопрос через RetrievalQA."""
        if self.qa_chain is None:
            raise RuntimeError("Вызовите load_and_index() перед query()")

        # TODO: вызовите self.qa_chain с вопросом
        # result = self.qa_chain.invoke({"query": question})
        # answer = result["result"]
        # source_docs = result["source_documents"]
        raise NotImplementedError("TODO: вызовите qa_chain и соберите RAGResult")

        return RAGResult(
            question=question,
            answer=answer,
            source_chunks=[doc.page_content for doc in source_docs],
            num_retrieved=len(source_docs),
        )

    def get_name(self) -> str:
        return "LangChain RAG"
