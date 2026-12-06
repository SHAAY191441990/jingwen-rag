"""关系型持久化层：SQLAlchemy 2.0，默认 SQLite，生产可切 PostgreSQL。"""

import os
from pathlib import Path

from sqlalchemy import create_engine
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


class Base(DeclarativeBase):
    pass


class ChunkRecord(Base):
    """文档切片的关系型记录。"""

    __tablename__ = "chunks"

    id: Mapped[int] = mapped_column(primary_key=True)
    source: Mapped[str] = mapped_column(index=True)
    index: Mapped[int] = mapped_column("chunk_index")
    text: Mapped[str]


def database_url_for(data_dir: Path) -> str:
    """返回数据库连接串：优先 DATABASE_URL，否则用 data_dir 下的 SQLite。"""
    env_url = os.getenv("DATABASE_URL", "").strip()
    if env_url:
        return env_url
    return f"sqlite:///{(data_dir / 'kb.db').as_posix()}"


def build_engine(data_dir: Path):
    """为给定 data_dir 构建数据库引擎并建表。"""
    url = database_url_for(data_dir)
    kwargs = {}
    if url.startswith("sqlite"):
        # 允许连接在请求线程间复用（TestClient/多线程场景）。
        kwargs["connect_args"] = {"check_same_thread": False}
    engine = create_engine(url, future=True, **kwargs)
    Base.metadata.create_all(engine)
    return engine
