"""阶段 8C 测试：对象存储抽象。"""

from app.storage import LocalStorage


def test_local_storage_save_read_delete(tmp_path):
    s = LocalStorage(tmp_path)

    s.save("a.txt", "苹果。".encode("utf-8"))
    assert s.exists("a.txt")
    assert s.read("a.txt") == "苹果。".encode("utf-8")
    assert s.list() == ["a.txt"]

    s.delete("a.txt")
    assert not s.exists("a.txt")
    assert s.list() == []


def test_local_storage_sanitizes_path(tmp_path):
    s = LocalStorage(tmp_path)

    s.save("../../evil.txt", b"x")

    assert (tmp_path / "evil.txt").exists()
    assert not (tmp_path.parent / "evil.txt").exists()
