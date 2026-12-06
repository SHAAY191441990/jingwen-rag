"""景文智核 —— FastAPI 接口（阶段 8A：安全与可诊断性增强）。"""

import json
import logging
import os
import time
import uuid
from pathlib import Path

from dotenv import load_dotenv
from fastapi import BackgroundTasks, Body, FastAPI, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field

from app.rag import KnowledgeBase

load_dotenv()

ROOT = Path(__file__).resolve().parent.parent
kb = KnowledgeBase(ROOT / "data")

app = FastAPI(title="景文智核 ---企业级RAG平台 RAG MVP", version="0.1.0")

# 可配置的单文件大小上限（字节），默认 10 MB。
MAX_UPLOAD_BYTES = int(os.getenv("MAX_UPLOAD_BYTES", str(10 * 1024 * 1024)))

ALLOWED_EXTENSIONS = {".pdf", ".md", ".txt"}
ALLOWED_CONTENT_TYPES = {
    "",
    "application/pdf",
    "application/octet-stream",
    "text/markdown",
    "text/x-markdown",
    "text/plain",
}

logger = logging.getLogger("app")
logger.setLevel(logging.INFO)
if not logger.handlers:
    _handler = logging.StreamHandler()
    _handler.setFormatter(logging.Formatter("%(message)s"))
    logger.addHandler(_handler)

# 单实例内存任务表：记录异步上传任务的生命周期与幂等状态（不持久化）。
TASKS: dict = {}


class QuestionRequest(BaseModel):
    question: str = Field(min_length=1, max_length=1000)


class BusinessError(Exception):
    """稳定业务错误：状态码 + 业务错误码 + 用户可读信息。"""

    def __init__(self, status_code: int, code: str, message: str):
        super().__init__(message)
        self.status_code = status_code
        self.code = code
        self.message = message


@app.exception_handler(BusinessError)
async def business_error_handler(request: Request, exc: BusinessError):
    request_id = getattr(request.state, "request_id", "-")
    request.state.error_code = exc.code
    return JSONResponse(
        status_code=exc.status_code,
        content={"code": exc.code, "message": exc.message, "request_id": request_id},
    )


@app.middleware("http")
async def structured_logging(request: Request, call_next):
    request_id = uuid.uuid4().hex[:16]
    request.state.request_id = request_id
    start = time.perf_counter()
    try:
        response = await call_next(request)
    except Exception:
        duration_ms = round((time.perf_counter() - start) * 1000, 2)
        logger.error(
            json.dumps(
                {
                    "request_id": request_id,
                    "operation": request.url.path,
                    "duration_ms": duration_ms,
                    "result": "error",
                    "error_code": "INTERNAL_ERROR",
                },
                ensure_ascii=False,
            )
        )
        raise
    duration_ms = round((time.perf_counter() - start) * 1000, 2)
    error_code = getattr(request.state, "error_code", None)
    result = "error" if error_code else ("ok" if response.status_code < 400 else "error")
    logger.info(
        json.dumps(
            {
                "request_id": request_id,
                "operation": request.url.path,
                "duration_ms": duration_ms,
                "result": result,
                "error_code": error_code,
            },
            ensure_ascii=False,
        )
    )
    return response


@app.get("/")
def index():
    return FileResponse(ROOT / "web" / "index.html")


@app.get("/health")
def health():
    return {"status": "ok", "chunks": len(kb.chunks)}


@app.get("/health/live")
def health_live():
    return {"status": "ok"}


@app.get("/health/ready")
def health_ready():
    return {"status": "ok", "chunks": len(kb.chunks)}


def _validate_upload(filename: str, content: bytes, content_type: str) -> str:
    """校验扩展名、大小、MIME 与 PDF 魔数；通过则返回清洗后的文件名。"""
    suffix = Path(filename or "").suffix.lower()
    if suffix not in ALLOWED_EXTENSIONS:
        raise BusinessError(
            400, "UPLOAD_INVALID_FORMAT", "不支持的文件格式，仅支持 PDF、Markdown、TXT"
        )
    if len(content) > MAX_UPLOAD_BYTES:
        raise BusinessError(
            400, "UPLOAD_TOO_LARGE", f"文件过大，最大允许 {MAX_UPLOAD_BYTES} 字节"
        )
    ct = (content_type or "").split(";")[0].strip().lower()
    if ct not in ALLOWED_CONTENT_TYPES:
        raise BusinessError(
            400, "UPLOAD_FORGED_TYPE", f"不支持的内容类型：{ct}"
        )
    if suffix == ".pdf" and not content.startswith(b"%PDF"):
        raise BusinessError(400, "UPLOAD_FORGED_TYPE", "文件内容与 .pdf 类型不符")
    return filename or "document.txt"


def _run_upload_task(task_id: str, filename: str, content: bytes) -> None:
    """异步上传的后台执行体，更新内存任务状态。"""
    task = TASKS[task_id]
    task["status"] = "running"
    try:
        count = kb.add_document(filename, content)
        task["status"] = "succeeded"
        task["result"] = {"filename": Path(filename).name, "chunks": count}
    except Exception:
        task["status"] = "failed"
        task["error_code"] = "UPLOAD_PROCESSING_FAILED"


@app.post("/api/upload")
async def upload(file: UploadFile):
    content = await file.read()
    filename = _validate_upload(file.filename or "", content, file.content_type or "")
    try:
        count = kb.add_document(filename, content)
    except Exception as exc:
        raise BusinessError(
            400, "UPLOAD_PROCESSING_FAILED", f"文档处理失败：{exc}"
        ) from exc
    return {"message": "上传成功", "filename": Path(filename).name, "chunks": count}


@app.post("/api/upload/async")
async def upload_async(file: UploadFile, background_tasks: BackgroundTasks):
    content = await file.read()
    filename = _validate_upload(file.filename or "", content, file.content_type or "")
    task_id = uuid.uuid4().hex[:16]
    TASKS[task_id] = {
        "task_id": task_id,
        "status": "pending",
        "operation": "upload",
        "filename": Path(filename).name,
    }
    background_tasks.add_task(_run_upload_task, task_id, filename, content)
    return {"task_id": task_id, "status": "pending"}


@app.get("/api/tasks/{task_id}")
def task_status(task_id: str):
    task = TASKS.get(task_id)
    if task is None:
        raise BusinessError(404, "TASK_NOT_FOUND", "任务不存在")
    return task


@app.get("/api/documents")
def list_documents():
    return {"documents": kb.list_documents()}


@app.get("/api/documents/{name}")
def document_status(name: str):
    safe_name = Path(name).name
    for doc in kb.list_documents():
        if doc["filename"] == safe_name:
            return {"filename": safe_name, "chunks": doc["chunks"], "status": "ready"}
    raise BusinessError(404, "DOCUMENT_NOT_FOUND", "文档不存在")


@app.delete("/api/documents/{name}")
def delete_document(name: str):
    safe_name = Path(name).name
    removed = kb.delete_document(safe_name)
    return {
        "message": "删除成功" if removed else "文档不存在，无需删除",
        "filename": safe_name,
        "removed": removed,
    }


@app.get("/api/backup")
def backup():
    return kb.backup()


@app.post("/api/restore")
def restore(payload: dict = Body(...)):
    try:
        count = kb.restore(payload)
    except Exception as exc:
        raise BusinessError(400, "RESTORE_INVALID", f"恢复失败：{exc}") from exc
    return {"message": "恢复成功", "chunks": count}


@app.post("/api/ask")
async def ask(req: QuestionRequest):
    try:
        result = await kb.answer(req.question)
    except Exception as exc:
        raise BusinessError(502, "ASK_FAILED", f"问答失败：{exc}") from exc
    return result
