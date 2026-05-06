import os
import json
from typing import Optional
from urllib import request

os.environ.setdefault("USE_TF", "0")

import faiss
import numpy as np
import torch
from openai import OpenAI
from pypdf import PdfReader
from transformers import AutoModel, AutoTokenizer

from rag_base import BaseRAG, RAGResult


class PyTorchRAG(BaseRAG):
    def __init__(
        self,
        llm_model: str = "gpt-4o-mini",
        embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2",
        chunk_size: int = 1000,
        chunk_overlap: int = 200,
        batch_size: int = 32,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
    ) -> None:
        self.embedding_model_name = embedding_model
        self.llm_model = llm_model
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.batch_size = batch_size
        self.device = "cpu"

        self.tokenizer = AutoTokenizer.from_pretrained(self.embedding_model_name)
        self.model = AutoModel.from_pretrained(self.embedding_model_name).to(self.device)
        self.model.eval()

        self.index: Optional[faiss.IndexFlatIP] = None
        self.all_chunks: list[str] = []

        resolved_api_key = api_key or os.getenv("OPENAI_API_KEY")
        resolved_base_url = base_url or os.getenv("OPENAI_BASE_URL")
        self.ollama_base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
        if resolved_api_key:
            self.client = OpenAI(api_key=resolved_api_key, base_url=resolved_base_url)
        else:
            self.client = None

    def load_and_index(self, pdf_paths: list[str]) -> int:
        if not pdf_paths:
            raise ValueError("Передайте хотя бы один PDF путь в load_and_index().")

        chunks: list[str] = []
        step = self.chunk_size - self.chunk_overlap
        if step <= 0:
            step = 1

        for pdf in pdf_paths:
            if not os.path.exists(pdf):
                raise FileNotFoundError(f"Файл не найден: {pdf}")

            reader = PdfReader(pdf)
            full_text = ""
            for page in reader.pages:
                page_text = page.extract_text()
                if page_text is None:
                    page_text = ""
                full_text += page_text + "\n"

            full_text = " ".join(full_text.split())
            i = 0
            while i < len(full_text):
                part = full_text[i : i + self.chunk_size]
                part = part.strip()
                if part:
                    chunks.append(part)
                i += step

        if len(chunks) == 0:
            raise ValueError("Не удалось извлечь текст из PDF для индексации.")

        vectors = []
        with torch.no_grad():
            pos = 0
            while pos < len(chunks):
                batch = chunks[pos : pos + self.batch_size]
                tokens = self.tokenizer(
                    batch,
                    padding=True,
                    truncation=True,
                    max_length=512,
                    return_tensors="pt",
                )
                tokens = tokens.to(self.device)
                out = self.model(**tokens)
                token_embeddings = out.last_hidden_state
                mask = tokens["attention_mask"].unsqueeze(-1).expand(token_embeddings.size()).float()
                summed = torch.sum(token_embeddings * mask, dim=1)
                counts = torch.clamp(mask.sum(dim=1), min=1e-9)
                pooled = summed / counts
                pooled = torch.nn.functional.normalize(pooled, p=2, dim=1)
                vectors.append(pooled.cpu().numpy().astype("float32"))
                pos += self.batch_size

        embeddings = np.vstack(vectors)
        self.index = faiss.IndexFlatIP(int(embeddings.shape[1]))
        self.index.add(embeddings)
        self.all_chunks = chunks
        return len(self.all_chunks)

    def query(self, question: str, k: int = 4) -> RAGResult:
        if self.index is None or len(self.all_chunks) == 0:
            raise RuntimeError("Вызовите load_and_index() перед query().")

        with torch.no_grad():
            tokens = self.tokenizer(
                [question],
                padding=True,
                truncation=True,
                max_length=512,
                return_tensors="pt",
            )
            tokens = tokens.to(self.device)
            out = self.model(**tokens)
            token_embeddings = out.last_hidden_state
            mask = tokens["attention_mask"].unsqueeze(-1).expand(token_embeddings.size()).float()
            summed = torch.sum(token_embeddings * mask, dim=1)
            counts = torch.clamp(mask.sum(dim=1), min=1e-9)
            pooled = summed / counts
            pooled = torch.nn.functional.normalize(pooled, p=2, dim=1)
            query_embedding = pooled.cpu().numpy().astype("float32")

        top_k = min(k, len(self.all_chunks))
        _, indices = self.index.search(query_embedding, top_k)
        selected_chunks = []
        for idx in indices[0]:
            if idx >= 0:
                selected_chunks.append(self.all_chunks[idx])

        context = "\n\n".join(selected_chunks)
        prompt = (
            "Answer only using the provided context.\n"
            "If the context is clearly insufficient, answer exactly: I don't know.\n\n"
            f"Context:\n{context}\n\n"
            f"Question: {question}\n"
            "Answer:"
        )

        answer = "I don't know"
        openai_ok = False
        if self.client is not None:
            try:
                resp = self.client.chat.completions.create(
                    model=self.llm_model,
                    temperature=0.0,
                    messages=[
                        {"role": "system", "content": "You are a precise QA assistant."},
                        {"role": "user", "content": prompt},
                    ],
                )
                txt = resp.choices[0].message.content
                if txt is not None and txt.strip() != "":
                    answer = txt.strip()
                    openai_ok = True
            except Exception:
                openai_ok = False

        if not openai_ok:
            try:
                url = self.ollama_base_url.rstrip("/") + "/api/chat"
                payload = {
                    "model": self.llm_model,
                    "messages": [
                        {"role": "system", "content": "You are a precise QA assistant."},
                        {"role": "user", "content": prompt},
                    ],
                    "stream": False,
                    "options": {"temperature": 0.0},
                }
                req = request.Request(
                    url,
                    data=json.dumps(payload).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with request.urlopen(req, timeout=120) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                    txt = data.get("message", {}).get("content", "")
                    if isinstance(txt, str) and txt.strip() != "":
                        answer = txt.strip()
            except Exception:
                answer = "I don't know"

        if answer.strip() == "":
            answer = "I don't know"

        return RAGResult(
            question=question,
            answer=answer,
            source_chunks=selected_chunks,
            num_retrieved=len(selected_chunks),
        )

    def get_name(self) -> str:
        return "PyTorch + FAISS RAG"

