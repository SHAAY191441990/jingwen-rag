"""阶段 5 + 8A 测试：FastAPI 接口（含安全校验、错误码、健康探针、日志脱敏）。"""

import logging
from pathlib import Path

from fastapi.testclient import TestClient

import app.main as main
from app.rag import KnowledgeBase


def _client(tmp_path, monkeypatch):
    kb = KnowledgeBase(tmp_path / "data")
    monkeypatch.setattr(main, "kb", kb)
    return TestClient(main.app), kb


def test_routes_registered():
    paths = {r.path for r in main.app.routes}
    assert {"/", "/health", "/api/upload", "/api/ask"} <= paths


def test_health(tmp_path, monkeypatch):
    client, kb = _client(tmp_path, monkeypatch)
    kb.add_document("a.txt", "苹果是一种水果。")

    resp = client.get("/health")

    assert resp.status_code == 200
    assert resp.json() == {"status": "ok", "chunks": 1}


def test_upload_legal(tmp_path, monkeypatch):
    client, kb = _client(tmp_path, monkeypatch)

    resp = client.post(
        "/api/upload",
        files={"file": ("政策.md", "商品签收后七天内可以申请退货。".encode("utf-8"), "text/markdown")},
    )

    assert resp.status_code == 200
    body = resp.json()
    assert body["filename"] == "政策.md"
    assert body["chunks"] >= 1
    assert "message" in body
    assert any(c.source == "政策.md" for c in kb.chunks)


def test_upload_illegal_format(tmp_path, monkeypatch):
    client, _ = _client(tmp_path, monkeypatch)

    resp = client.post(
        "/api/upload",
        files={"file": ("bad.exe", b"xx", "application/octet-stream")},
    )

    assert resp.status_code == 400


def test_upload_processing_error_returns_400(tmp_path, monkeypatch):
    client, kb = _client(tmp_path, monkeypatch)

    def boom(filename, content):
        raise ValueError("解析失败")

    monkeypatch.setattr(kb, "add_document", boom)

    resp = client.post(
        "/api/upload",
        files={"file": ("a.txt", b"x", "text/plain")},
    )

    assert resp.status_code == 400
    body = resp.json()
    assert body["code"] == "UPLOAD_PROCESSING_FAILED"
    assert "文档处理失败" in body["message"]
    assert "request_id" in body


def test_ask_empty_question_returns_422(tmp_path, monkeypatch):
    client, _ = _client(tmp_path, monkeypatch)

    assert client.post("/api/ask", json={"question": ""}).status_code == 422
    assert client.post("/api/ask", json={"question": "x" * 1001}).status_code == 422


def test_ask_no_api_key(tmp_path, monkeypatch):
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    client, kb = _client(tmp_path, monkeypatch)
    kb.add_document("政策.md", "商品签收后七天内可以申请退货。")

    resp = client.post("/api/ask", json={"question": "几天内可以退货"})

    assert resp.status_code == 200
    body = resp.json()
    assert "未配置大模型" in body["answer"]
    assert "七天内" in body["answer"]
    assert body["sources"]


def test_ask_error_returns_502(tmp_path, monkeypatch):
    class BoomKB:
        async def answer(self, question):
            raise RuntimeError("模型调用失败：HTTP 500")

    monkeypatch.setattr(main, "kb", BoomKB())
    client = TestClient(main.app)

    resp = client.post("/api/ask", json={"question": "正常问题"})

    assert resp.status_code == 502
    body = resp.json()
    assert body["code"] == "ASK_FAILED"
    assert "问答失败" in body["message"]
    assert "request_id" in body


def test_full_flow_upload_markdown_and_ask(tmp_path, monkeypatch):
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    client, _ = _client(tmp_path, monkeypatch)

    assert client.get("/health").json() == {"status": "ok", "chunks": 0}

    sample_path = (
        Path(__file__).resolve().parent.parent / "sample_docs" / "售后政策.md"
    )
    content = sample_path.read_text(encoding="utf-8")

    upload = client.post(
        "/api/upload",
        files={"file": ("售后政策.md", content.encode("utf-8"), "text/markdown")},
    )
    assert upload.status_code == 200
    assert upload.json()["chunks"] >= 1

    ask = client.post("/api/ask", json={"question": "几天内可以退货"})
    assert ask.status_code == 200
    body = ask.json()
    assert "七天内" in body["answer"]
    assert body["sources"]


# ---------- 阶段 8A：安全校验与可诊断性 ----------

def test_upload_oversized_rejected(tmp_path, monkeypatch):
    monkeypatch.setattr(main, "MAX_UPLOAD_BYTES", 10)
    client, _ = _client(tmp_path, monkeypatch)

    resp = client.post(
        "/api/upload",
        files={"file": ("big.txt", b"x" * 100, "text/plain")},
    )

    assert resp.status_code == 400
    body = resp.json()
    assert body["code"] == "UPLOAD_TOO_LARGE"
    assert "request_id" in body


def test_upload_forged_pdf_rejected(tmp_path, monkeypatch):
    client, _ = _client(tmp_path, monkeypatch)

    resp = client.post(
        "/api/upload",
        files={"file": ("fake.pdf", b"this is not a pdf", "application/pdf")},
    )

    assert resp.status_code == 400
    assert resp.json()["code"] == "UPLOAD_FORGED_TYPE"


def test_upload_mismatched_mime_rejected(tmp_path, monkeypatch):
    client, _ = _client(tmp_path, monkeypatch)

    resp = client.post(
        "/api/upload",
        files={"file": ("a.txt", b"hello", "image/png")},
    )

    assert resp.status_code == 400
    assert resp.json()["code"] == "UPLOAD_FORGED_TYPE"


def test_upload_path_traversal_sanitized(tmp_path, monkeypatch):
    client, kb = _client(tmp_path, monkeypatch)

    resp = client.post(
        "/api/upload",
        files={"file": ("../../evil.txt", "越权".encode("utf-8"), "text/plain")},
    )

    assert resp.status_code == 200
    assert resp.json()["filename"] == "evil.txt"
    assert (kb.upload_dir / "evil.txt").exists()


def test_health_live_and_ready(tmp_path, monkeypatch):
    client, kb = _client(tmp_path, monkeypatch)
    kb.add_document("a.txt", "苹果是一种水果。")

    live = client.get("/health/live")
    assert live.status_code == 200
    assert live.json() == {"status": "ok"}

    ready = client.get("/health/ready")
    assert ready.status_code == 200
    assert ready.json() == {"status": "ok", "chunks": 1}


def test_logs_do_not_leak_content(tmp_path, monkeypatch, caplog):
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    client, _ = _client(tmp_path, monkeypatch)
    secret = "绝密内容不应出现在日志中"

    with caplog.at_level(logging.INFO):
        client.post(
            "/api/upload",
            files={"file": ("a.txt", secret.encode("utf-8"), "text/plain")},
        )

    assert secret not in caplog.text


# ---------- 阶段 8B：文档列表、删除、状态与异步任务 ----------

def test_list_documents_endpoint(tmp_path, monkeypatch):
    client, kb = _client(tmp_path, monkeypatch)
    kb.add_document("a.txt", "苹果是一种水果。")

    resp = client.get("/api/documents")

    assert resp.status_code == 200
    assert {"filename": "a.txt", "chunks": 1} in resp.json()["documents"]


def test_document_status_found_and_not_found(tmp_path, monkeypatch):
    client, kb = _client(tmp_path, monkeypatch)
    kb.add_document("a.txt", "苹果是一种水果。")

    ok = client.get("/api/documents/a.txt")
    assert ok.status_code == 200
    assert ok.json() == {"filename": "a.txt", "chunks": 1, "status": "ready"}

    missing = client.get("/api/documents/不存在.txt")
    assert missing.status_code == 404
    assert missing.json()["code"] == "DOCUMENT_NOT_FOUND"


def test_delete_document_endpoint_idempotent(tmp_path, monkeypatch):
    client, kb = _client(tmp_path, monkeypatch)
    kb.add_document("a.txt", "苹果是一种水果。")

    first = client.delete("/api/documents/a.txt")
    assert first.status_code == 200
    assert first.json()["removed"] >= 1
    assert kb.list_documents() == []

    second = client.delete("/api/documents/a.txt")
    assert second.status_code == 200
    assert second.json()["removed"] == 0


def test_upload_async_task_succeeds(tmp_path, monkeypatch):
    client, kb = _client(tmp_path, monkeypatch)

    resp = client.post(
        "/api/upload/async",
        files={"file": ("政策.md", "商品签收后七天内可以申请退货。".encode("utf-8"), "text/markdown")},
    )

    assert resp.status_code == 200
    task_id = resp.json()["task_id"]
    assert resp.json()["status"] == "pending"

    status = client.get(f"/api/tasks/{task_id}")
    assert status.status_code == 200
    assert status.json()["status"] == "succeeded"
    assert status.json()["result"]["chunks"] >= 1
    assert any(c.source == "政策.md" for c in kb.chunks)


def test_task_not_found(tmp_path, monkeypatch):
    client, _ = _client(tmp_path, monkeypatch)

    resp = client.get("/api/tasks/不存在的任务")

    assert resp.status_code == 404
    assert resp.json()["code"] == "TASK_NOT_FOUND"


# ---------- 阶段 8C：备份与恢复接口 ----------

def test_backup_and_restore_endpoints(tmp_path, monkeypatch):
    client, kb = _client(tmp_path, monkeypatch)
    kb.add_document("a.txt", "苹果是一种水果。")

    backup = client.get("/api/backup")
    assert backup.status_code == 200
    assert backup.json()["chunks"]

    client.delete("/api/documents/a.txt")
    assert kb.chunks == []

    restore = client.post("/api/restore", json={"chunks": backup.json()["chunks"]})
    assert restore.status_code == 200
    assert restore.json()["chunks"] >= 1
    assert any(c.source == "a.txt" for c in kb.chunks)
