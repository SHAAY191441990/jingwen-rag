# 景文智核 API 速览

启动后访问 [Swagger UI](http://127.0.0.1:8001/docs)。所有 API 均为当前 MVP 的本地演示接口，没有鉴权层。

| 方法 | 路径 | 用途 |
|---|---|---|
| GET | `/health` | 服务状态、切片数 |
| GET | `/health/live` | 存活探针 |
| GET | `/health/ready` | 当前就绪信息 |
| POST | `/api/upload` | multipart 字段 `file`，同步解析文档 |
| POST | `/api/upload/async` | 提交后台上传，返回 task_id |
| GET | `/api/tasks/{task_id}` | 查询 pending/running/succeeded/failed |
| GET | `/api/documents` | 文档名与切片数量 |
| GET | `/api/documents/{name}` | 单个文档入库状态 |
| DELETE | `/api/documents/{name}` | 删除文档，重复删除保持幂等 |
| POST | `/api/ask` | `{"question":"几天内可以退货？"}` |
| GET | `/api/backup` | 导出切片快照 |
| POST | `/api/restore` | 以切片快照全量恢复 |

问答返回结构：

```json
{
  "answer": "回答文本或检索原文",
  "sources": [
    {"source": "售后政策.md", "index": 0, "text": "相关原文", "score": 0.2344}
  ]
}
```

上面的分数仅为结构示例，实际值随问题与文档变化。切片编号从 0 开始；默认最多返回 3 个正相关片段。

业务错误返回 `code`、`message`、`request_id`。常见 code 包括 `UPLOAD_INVALID_FORMAT`、`UPLOAD_TOO_LARGE`、`UPLOAD_FORGED_TYPE`、`UPLOAD_PROCESSING_FAILED`、`ASK_FAILED`、`DOCUMENT_NOT_FOUND`、`TASK_NOT_FOUND` 和 `RESTORE_INVALID`。请求字段不满足 Pydantic 约束时仍采用 FastAPI 的 422 校验响应。
