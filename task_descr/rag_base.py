from abc import ABC, abstractmethod
from dataclasses import dataclass


@dataclass
class RAGResult:
    question: str
    answer: str
    source_chunks: list[str]
    num_retrieved: int


class BaseRAG(ABC):

    @abstractmethod
    def load_and_index(self, pdf_paths: list[str]) -> int:
        """
        Загрузить PDF-файлы, разбить на чанки и проиндексировать.

        Args:
            pdf_paths: список путей к PDF-файлам.

        Returns:
            Количество проиндексированных чанков.
        """

    @abstractmethod
    def query(self, question: str, k: int = 4) -> RAGResult:
        """
        Ответить на вопрос, используя RAG.

        Args:
            question: вопрос на естественном языке.
            k: количество чанков для retrieval.

        Returns:
            RAGResult с ответом и метаданными.
        """

    @abstractmethod
    def get_name(self) -> str:
        """Вернуть название реализации (для вывода и графиков)."""
