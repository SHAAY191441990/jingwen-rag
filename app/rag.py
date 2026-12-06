"""景文智核 —— 数据结构、持久化、解析切片、TF-IDF 检索与可选 LLM 回答（阶段 8C）。

本模块定义文档切片（Chunk）与知识库（KnowledgeBase）。阶段 8C 起，切片持久化由
JSON 文件迁移到关系型数据库（SQLAlchemy，默认 SQLite、生产可切 PostgreSQL），
文件落盘由 StorageBackend 抽象承担（本地实现，预留对象存储）。TF-IDF 检索、
无模型降级与可选 LLM 回答保持既有契约。
"""

import os
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, List, Optional

import httpx
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from app.db import ChunkRecord, build_engine
from app.storage import LocalStorage, StorageBackend


@dataclass
class Chunk:
    """文档切片：来自某个源文件、按序编号的一段文本。"""

    source: str
    index: int
    text: str


@dataclass
class KnowledgeBase:
    """基于关系型数据库与对象存储的知识库。"""

    data_dir: Path
    upload_dir: Path = field(init=False)
    chunks: List[Chunk] = field(default_factory=list)

    # 字符级 TF-IDF 向量器与文档矩阵；空库时为 None。
    vectorizer: Optional[Any] = None
    matrix: Optional[Any] = None

    def __post_init__(self) -> None:
        self.upload_dir = self.data_dir / "uploads"
        self.storage: StorageBackend = LocalStorage(self.upload_dir)
        self.engine = build_engine(self.data_dir)
        self._load()

    def _load(self) -> None:
        """从数据库恢复切片并重建向量。"""
        with Session(self.engine) as session:
            records = session.execute(
                select(ChunkRecord).order_by(ChunkRecord.source, ChunkRecord.index)
            ).scalars().all()
        self.chunks = [
            Chunk(source=r.source, index=r.index, text=r.text) for r in records
        ]
        self._rebuild_vectors()

    def _save(self) -> None:
        """在单个事务内全量替换切片记录（原子提交，失败自动回滚）。"""
        with Session(self.engine) as session, session.begin():
            session.execute(delete(ChunkRecord))
            for chunk in self.chunks:
                session.add(
                    ChunkRecord(source=chunk.source, index=chunk.index, text=chunk.text)
                )

    def _rebuild_vectors(self) -> None:
        """重建字符级 TF-IDF 向量与矩阵；空库时两者置为 None。"""
        if not self.chunks:
            self.vectorizer = None
            self.matrix = None
            return
        self.vectorizer = TfidfVectorizer(analyzer="char", ngram_range=(2, 4))
        self.matrix = self.vectorizer.fit_transform([c.text for c in self.chunks])

    def search(self, question: str, top_k: int = 3) -> List[dict]:
        """检索与问题最相关的切片，按分数降序返回至多 top_k 项。"""
        if not self.chunks or self.vectorizer is None or self.matrix is None:
            return []

        qvec = self.vectorizer.transform([question])
        scores = cosine_similarity(qvec, self.matrix)[0]

        results: List[dict] = []
        for idx in scores.argsort()[::-1]:  # 降序
            score = float(scores[idx])
            if score <= 0:
                break  # 降序排列，其后均为 0，直接停止
            chunk = self.chunks[idx]
            results.append(
                {
                    "source": chunk.source,
                    "index": chunk.index,
                    "text": chunk.text,
                    "score": round(score, 4),
                }
            )
            if len(results) >= top_k:
                break
        return results

    async def answer(self, question: str, transport: Optional[Any] = None) -> dict:
        """检索并生成回答。

        无资料时提示上传；无密钥时降级返回检索原文；有密钥时调用 OpenAI 兼容接口。
        transport 仅用于测试注入 MockTransport，生产环境保持默认。
        """
        sources = self.search(question)
        if not sources:
            return {
                "answer": "知识库里还没有找到相关资料，请先上传文档。",
                "sources": [],
            }

        api_key = os.getenv("LLM_API_KEY", "").strip()
        if not api_key:
            raw = "\n\n".join(s["text"] for s in sources)
            return {
                "answer": "未配置大模型，先返回检索到的相关原文：" + raw,
                "sources": sources,
            }

        base_url = (
            os.getenv("LLM_BASE_URL")
            or "https://dashscope.aliyuncs.com/compatible-mode/v1"
        ).rstrip("/")
        model = os.getenv("LLM_MODEL") or "qwen-plus"

        context = "\n\n".join(
            f"资料 {i + 1}（来源：{s['source']}）：\n{s['text']}"
            for i, s in enumerate(sources)
        )
        payload = {
            "model": model,
            "messages": [
                {
                    "role": "system",
                    "content": "你是知识库助手。只能依据给定资料回答；资料不足时请明确说明。",
                },
                {
                    "role": "user",
                    "content": f"资料如下：\n{context}\n\n问题：{question}",
                },
            ],
            "temperature": 0.2,
        }

        async with httpx.AsyncClient(
            timeout=60, trust_env=False, transport=transport
        ) as client:
            response = await client.post(
                base_url + "/chat/completions",
                headers={"Authorization": f"Bearer {api_key}"},
                json=payload,
            )

        if response.is_error:
            raise RuntimeError(
                f"模型调用失败：HTTP {response.status_code}，{response.text[:500]}"
            )

        answer_text = response.json()["choices"][0]["message"]["content"]
        return {"answer": answer_text, "sources": sources}

    @staticmethod
    def extract_text(path: Path) -> str:
        """从 PDF / Markdown / TXT 文件提取文本。"""
        suffix = path.suffix.lower()
        if suffix in (".md", ".txt"):
            return path.read_text(encoding="utf-8")
        if suffix == ".pdf":
            reader = PdfReader(str(path))
            pages = [page.extract_text() or "" for page in reader.pages]
            return "\n".join(pages)
        raise ValueError(
            f"仅支持 PDF、Markdown、TXT 文件格式，收到后缀: {suffix or '(无)'}"
        )

    @staticmethod
    def split_text(text: str, chunk_size: int = 500, overlap: int = 80) -> List[str]:
        """将文本切分为切片列表。

        统一换行符并去首尾空白；空文本返回空列表；用两个及以上换行分段；优先把
        完整段落合并进当前切片；超长段落按 max(1, chunk_size - overlap) 滑窗切分。
        """
        text = text.replace("\r\n", "\n").replace("\r", "\n").strip()
        if not text:
            return []

        step = max(1, chunk_size - overlap)
        paragraphs = [p.strip() for p in re.split(r"\n{2,}", text) if p.strip()]

        chunks: List[str] = []
        current = ""
        for para in paragraphs:
            if len(para) > chunk_size:
                if current:
                    chunks.append(current)
                    current = ""
                start = 0
                while start < len(para):
                    chunks.append(para[start : start + chunk_size])
                    start += step
            elif current and len(current) + 1 + len(para) > chunk_size:
                chunks.append(current)
                current = para
            elif not current:
                current = para
            else:
                current = current + "\n" + para

        if current:
            chunks.append(current)

        return chunks

    def add_document(self, filename: str, content: "str | bytes") -> int:
        """将文档存入对象存储，解析切片并原子持久化到数据库。

        同名文档旧切片被替换；返回本次新增的切片数量。
        """
        safe_name = Path(filename).name
        data = content.encode("utf-8") if isinstance(content, str) else content

        self.storage.save(safe_name, data)
        text = self.extract_text(self.upload_dir / safe_name)
        pieces = self.split_text(text)

        self.chunks = [c for c in self.chunks if c.source != safe_name]
        new_chunks = [
            Chunk(source=safe_name, index=i, text=piece)
            for i, piece in enumerate(pieces)
        ]
        self.chunks.extend(new_chunks)
        self._save()
        self._rebuild_vectors()
        return len(new_chunks)

    def list_documents(self) -> List[dict]:
        """按文件名聚合已上传文档及其切片数。"""
        counts: dict = {}
        for chunk in self.chunks:
            counts[chunk.source] = counts.get(chunk.source, 0) + 1
        return [
            {"filename": name, "chunks": n}
            for name, n in sorted(counts.items())
        ]

    def delete_document(self, filename: str) -> int:
        """删除指定文档的切片与存储文件，原子持久化；不存在时返回 0（幂等）。"""
        safe_name = Path(filename).name
        before = len(self.chunks)
        self.chunks = [c for c in self.chunks if c.source != safe_name]
        removed = before - len(self.chunks)
        if removed == 0:
            return 0
        self.storage.delete(safe_name)
        self._save()
        self._rebuild_vectors()
        return removed

    def backup(self) -> dict:
        """导出全部切片为可恢复的快照。"""
        return {"chunks": [asdict(c) for c in self.chunks]}

    def restore(self, snapshot: dict) -> int:
        """用快照全量替换切片并持久化；返回切片数。"""
        items = snapshot.get("chunks", [])
        self.chunks = [
            Chunk(source=it["source"], index=it["index"], text=it["text"])
            for it in items
        ]
        self._save()
        self._rebuild_vectors()
        return len(self.chunks)
