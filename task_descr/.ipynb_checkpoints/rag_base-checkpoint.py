"""
Абстрактный базовый класс для всех реализаций RAG.

Все три задания (LangChain, LCEL, low-level) должны реализовывать этот интерфейс.
Это позволяет запускать одинаковые тесты и визуализации для любого решения.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass


@dataclass
class RAGResult:
    """Результат запроса к RAG-системе."""

    question: str
    answer: str
    source_chunks: list[str]          # текст retrieved чанков
    num_retrieved: int                 # сколько чанков нашли


class BaseRAG(ABC):
    """
    Интерфейс RAG-системы.

    Все реализации (LangChain, LCEL, low-level) должны наследоваться от этого класса
    и реализовывать три метода ниже.
    """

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
