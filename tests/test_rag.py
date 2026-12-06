"""阶段 1–4 测试：数据结构、持久化、解析切片、TF-IDF 检索与可选 LLM 回答。"""

import asyncio
import json

import httpx
import pytest

from app.rag import Chunk, KnowledgeBase


# ---------- 阶段 1：数据结构与 JSON 持久化 ----------

def test_empty_knowledge_base_can_be_created(tmp_path):
    kb = KnowledgeBase(data_dir=tmp_path)

    assert kb.chunks == []
    assert kb.upload_dir == tmp_path / "uploads"
    assert kb.upload_dir.is_dir()
    assert kb.list_documents() == []


def test_save_and_reload_preserves_chinese_chunk(tmp_path):
    kb = KnowledgeBase(data_dir=tmp_path)
    chunk = Chunk(
        source="测试文档.pdf",
        index=0,
        text="景文智核是一个企业级 RAG 平台，用于构建可检索的知识库。",
    )
    kb.chunks.append(chunk)
    kb._save()

    reloaded = KnowledgeBase(data_dir=tmp_path)
    assert reloaded.chunks == kb.chunks
    assert len(reloaded.chunks) == 1
    assert reloaded.chunks[0] == chunk
    assert reloaded.chunks[0].source == "测试文档.pdf"
    assert reloaded.chunks[0].index == 0
    assert reloaded.chunks[0].text == "景文智核是一个企业级 RAG 平台，用于构建可检索的知识库。"


# ---------- 阶段 2：文档解析与切片 ----------

def test_split_text_empty_returns_empty():
    assert KnowledgeBase.split_text("") == []
    assert KnowledgeBase.split_text("   \n\r\n  ") == []


def test_add_document_preserves_key_content(tmp_path):
    kb = KnowledgeBase(data_dir=tmp_path)
    content = "第一部分：引言\n\n景文智核是一个企业级 RAG 平台。\n\n第三部分：结语"
    n = kb.add_document("doc.txt", content)

    joined = "\n".join(c.text for c in kb.chunks)
    assert "第一部分：引言" in joined
    assert "景文智核是一个企业级 RAG 平台。" in joined
    assert "第三部分：结语" in joined
    assert n == 1
    assert len(kb.chunks) == 1


def test_split_text_long_paragraph_produces_multiple_chunks():
    para = "超长段落内容用于测试。" * 100  # 1100 字符
    chunks = KnowledgeBase.split_text(para, chunk_size=500, overlap=80)

    assert len(chunks) > 1
    assert all(c for c in chunks)  # 无空切片
    # 首尾内容不丢失
    assert chunks[0].startswith(para[:10])
    assert chunks[-1].endswith(para[-10:])
    # 相邻切片存在 overlap 重叠
    assert chunks[0][-80:] == chunks[1][:80]


def test_path_like_filename_stays_inside_uploads(tmp_path):
    kb = KnowledgeBase(data_dir=tmp_path)
    n = kb.add_document("../../outside.txt", "越权路径内容")

    assert n == 1
    assert kb.chunks[0].source == "outside.txt"
    dest = kb.upload_dir / "outside.txt"
    assert dest.exists()
    assert dest.resolve().parent == kb.upload_dir.resolve()


def test_same_name_document_replaces_old_chunks(tmp_path):
    kb = KnowledgeBase(data_dir=tmp_path)
    kb.add_document("doc.txt", "第一版内容。")
    kb.add_document("doc.txt", "第二版内容，完全不同的文本。")

    chunks = [c for c in kb.chunks if c.source == "doc.txt"]
    assert len(chunks) == 1
    assert chunks[0].text == "第二版内容，完全不同的文本。"
    assert all("第一版内容" not in c.text for c in kb.chunks)

    reloaded = KnowledgeBase(data_dir=tmp_path)
    assert [c.source for c in reloaded.chunks] == ["doc.txt"]
    assert reloaded.chunks[0].text == "第二版内容，完全不同的文本。"


def test_markdown_import(tmp_path):
    kb = KnowledgeBase(data_dir=tmp_path)
    md = (
        "# 标题\n\n"
        "这是第一段 Markdown 内容。\n\n"
        "- 列表项一\n"
        "- 列表项二\n\n"
        "## 第二小节\n\n"
        "结尾段落。"
    )
    n = kb.add_document("notes.md", md)

    joined = "\n".join(c.text for c in kb.chunks)
    assert "# 标题" in joined
    assert "列表项二" in joined
    assert "结尾段落" in joined
    assert n >= 1


def test_extract_text_unsupported_suffix_raises(tmp_path):
    bad = tmp_path / "file.xyz"
    bad.write_text("hello", encoding="utf-8")

    with pytest.raises(ValueError) as exc_info:
        KnowledgeBase.extract_text(bad)

    message = str(exc_info.value)
    assert "PDF" in message
    assert "Markdown" in message
    assert "TXT" in message


# ---------- 阶段 3：TF-IDF 检索 ----------

def test_search_empty_knowledge_base(tmp_path):
    kb = KnowledgeBase(data_dir=tmp_path)
    assert kb.search("任何问题") == []
    assert kb.vectorizer is None
    assert kb.matrix is None


def test_search_recalls_relevant_fact(tmp_path):
    kb = KnowledgeBase(data_dir=tmp_path)
    kb.add_document("policy.txt", "商品签收后七天内可以申请退货。")
    results = kb.search("几天内可以退货")

    assert results
    assert results[0]["score"] > 0
    assert "七天内" in results[0]["text"]


def test_search_returns_source_index_text_score(tmp_path):
    kb = KnowledgeBase(data_dir=tmp_path)
    kb.add_document("a.txt", "苹果是一种常见的水果，富含维生素。")
    kb.add_document("b.txt", "香蕉富含钾元素。")

    results = kb.search("苹果维生素")

    assert results
    for r in results:
        assert set(r.keys()) == {"source", "index", "text", "score"}
        assert isinstance(r["source"], str)
        assert isinstance(r["index"], int)
        assert isinstance(r["text"], str)
        assert isinstance(r["score"], float)
        assert r["score"] == round(r["score"], 4)  # 已四舍五入到四位小数


def test_search_sorted_descending(tmp_path):
    kb = KnowledgeBase(data_dir=tmp_path)
    kb.add_document("a.txt", "苹果是一种常见的水果，富含维生素。")
    kb.add_document("b.txt", "苹果派很好吃。")
    kb.add_document("c.txt", "香蕉富含钾元素。")

    results = kb.search("苹果维生素")

    scores = [r["score"] for r in results]
    assert len(results) == 2  # c.txt 无关，被 score<=0 过滤
    assert scores == sorted(scores, reverse=True)
    assert results[0]["source"] == "a.txt"


def test_search_top_k_limit(tmp_path):
    kb = KnowledgeBase(data_dir=tmp_path)
    for i in range(5):
        kb.add_document(f"doc{i}.txt", "苹果是一种常见的水果，富含维生素。")

    assert len(kb.search("苹果维生素", top_k=2)) == 2
    assert len(kb.search("苹果维生素")) == 3  # 默认 top_k=3


def test_search_unrelated_query_returns_empty(tmp_path):
    kb = KnowledgeBase(data_dir=tmp_path)
    kb.add_document("a.txt", "苹果是一种常见的水果。")

    assert kb.search("量子计算机") == []


def test_search_works_after_reload(tmp_path):
    kb = KnowledgeBase(data_dir=tmp_path)
    kb.add_document("policy.txt", "商品签收后七天内可以申请退货。")

    reloaded = KnowledgeBase(data_dir=tmp_path)  # 重新加载，向量应重建
    results = reloaded.search("几天内可以退货")

    assert results
    assert "七天内" in results[0]["text"]


# ---------- 阶段 4：可选 LLM 回答 ----------

def test_answer_no_sources(tmp_path):
    kb = KnowledgeBase(data_dir=tmp_path)

    result = asyncio.run(kb.answer("随便问点什么"))

    assert result["answer"] == "知识库里还没有找到相关资料，请先上传文档。"
    assert result["sources"] == []


def test_answer_no_api_key_returns_raw_sources(tmp_path, monkeypatch):
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    kb = KnowledgeBase(data_dir=tmp_path)
    kb.add_document("policy.txt", "商品签收后七天内可以申请退货。")

    result = asyncio.run(kb.answer("几天内可以退货"))

    assert result["answer"].startswith("未配置大模型，先返回检索到的相关原文：")
    assert "七天内" in result["answer"]
    assert result["sources"]


def test_answer_llm_success(tmp_path, monkeypatch):
    monkeypatch.setenv("LLM_API_KEY", "test-key")

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        assert (
            str(request.url)
            == "https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions"
        )
        assert request.headers["Authorization"] == "Bearer test-key"
        assert body["model"] == "qwen-plus"
        assert body["temperature"] == 0.2
        assert body["messages"][0]["role"] == "system"
        assert (
            body["messages"][0]["content"]
            == "你是知识库助手。只能依据给定资料回答；资料不足时请明确说明。"
        )
        assert "资料 1（来源：policy.txt）" in body["messages"][1]["content"]
        return httpx.Response(
            200, json={"choices": [{"message": {"content": "根据资料，七天内可以退货。"}}]}
        )

    kb = KnowledgeBase(data_dir=tmp_path)
    kb.add_document("policy.txt", "商品签收后七天内可以申请退货。")

    result = asyncio.run(
        kb.answer("几天内可以退货", transport=httpx.MockTransport(handler))
    )

    assert result["answer"] == "根据资料，七天内可以退货。"
    assert result["sources"]


def test_answer_llm_error_raises_runtime_error(tmp_path, monkeypatch):
    monkeypatch.setenv("LLM_API_KEY", "test-key")

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, text="内部错误" * 200)  # 800 字符，检验 [:500] 截断

    kb = KnowledgeBase(data_dir=tmp_path)
    kb.add_document("policy.txt", "商品签收后七天内可以申请退货。")

    with pytest.raises(RuntimeError) as exc_info:
        asyncio.run(
            kb.answer("几天内可以退货", transport=httpx.MockTransport(handler))
        )

    message = str(exc_info.value)
    assert "500" in message
    assert "内部错误" in message


# ---------- 阶段 8C：事务回滚（DB 写入失败保留上一版数据） ----------

def test_db_write_failure_keeps_previous_chunks(tmp_path, monkeypatch):
    kb = KnowledgeBase(data_dir=tmp_path)
    kb.add_document("a.txt", "旧内容。")

    def failing_save():
        raise OSError("数据库写入失败")

    monkeypatch.setattr(kb, "_save", failing_save)

    with pytest.raises(OSError):
        kb.add_document("b.txt", "新内容。")

    # 磁盘（数据库）仍是旧内容
    reloaded = KnowledgeBase(data_dir=tmp_path)
    assert [c.source for c in reloaded.chunks] == ["a.txt"]


# ---------- 阶段 8B：文档生命周期与幂等 ----------

def test_list_documents_aggregates_by_source(tmp_path):
    kb = KnowledgeBase(data_dir=tmp_path)
    kb.add_document("a.txt", "苹果是一种水果。")
    kb.add_document("b.txt", "香蕉富含钾元素。")

    docs = kb.list_documents()

    assert {d["filename"] for d in docs} == {"a.txt", "b.txt"}
    assert all(d["chunks"] >= 1 for d in docs)


def test_delete_document_removes_chunks_and_file(tmp_path):
    kb = KnowledgeBase(data_dir=tmp_path)
    kb.add_document("a.txt", "苹果是一种水果。")
    kb.add_document("b.txt", "香蕉富含钾元素。")

    removed = kb.delete_document("a.txt")

    assert removed >= 1
    assert all(c.source != "a.txt" for c in kb.chunks)
    assert not (kb.upload_dir / "a.txt").exists()
    # 持久化后重载保持一致
    reloaded = KnowledgeBase(data_dir=tmp_path)
    assert [c.source for c in reloaded.chunks] == ["b.txt"]


def test_delete_document_is_idempotent(tmp_path):
    kb = KnowledgeBase(data_dir=tmp_path)
    kb.add_document("a.txt", "苹果是一种水果。")

    assert kb.delete_document("a.txt") >= 1
    assert kb.delete_document("a.txt") == 0
    assert kb.delete_document("missing.txt") == 0


# ---------- 阶段 8C：数据库持久化与备份/恢复 ----------

def test_reload_reads_from_database(tmp_path):
    kb = KnowledgeBase(data_dir=tmp_path)
    kb.add_document("policy.txt", "商品签收后七天内可以申请退货。")

    reloaded = KnowledgeBase(data_dir=tmp_path)

    assert [c.source for c in reloaded.chunks] == ["policy.txt"]
    assert "七天内" in reloaded.chunks[0].text


def test_backup_and_restore_roundtrip(tmp_path):
    kb = KnowledgeBase(data_dir=tmp_path)
    kb.add_document("policy.txt", "商品签收后七天内可以申请退货。")
    snapshot = kb.backup()

    kb.delete_document("policy.txt")
    assert kb.chunks == []

    restored = kb.restore(snapshot)

    assert restored >= 1
    assert [c.source for c in kb.chunks] == ["policy.txt"]

    reloaded = KnowledgeBase(data_dir=tmp_path)
    assert [c.source for c in reloaded.chunks] == ["policy.txt"]
