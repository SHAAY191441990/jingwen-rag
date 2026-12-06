"""对象存储抽象：本地文件系统实现，预留对象存储（S3/MinIO）。"""

import os
from abc import ABC, abstractmethod
from pathlib import Path


class StorageBackend(ABC):
    """文档二进制内容的存储接口。"""

    @abstractmethod
    def save(self, key: str, data: bytes) -> None:
        """保存 key 对应内容。"""

    @abstractmethod
    def read(self, key: str) -> bytes:
        """读取 key 对应内容。"""

    @abstractmethod
    def delete(self, key: str) -> None:
        """删除 key 对应内容（不存在则静默）。"""

    @abstractmethod
    def exists(self, key: str) -> bool:
        """判断 key 是否存在。"""

    @abstractmethod
    def list(self) -> "list[str]":
        """列出全部 key。"""


class LocalStorage(StorageBackend):
    """以本地目录为根的对象存储实现；key 清洗为文件名，防止路径越界。"""

    def __init__(self, root: Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def _path(self, key: str) -> Path:
        return self.root / Path(key).name

    def save(self, key: str, data: bytes) -> None:
        target = self._path(key)
        tmp = target.with_name(target.name + ".tmp")
        tmp.write_bytes(data)
        os.replace(tmp, target)

    def read(self, key: str) -> bytes:
        return self._path(key).read_bytes()

    def delete(self, key: str) -> None:
        p = self._path(key)
        if p.exists():
            p.unlink()

    def exists(self, key: str) -> bool:
        return self._path(key).exists()

    def list(self) -> "list[str]":
        return [p.name for p in self.root.iterdir() if p.is_file()]
