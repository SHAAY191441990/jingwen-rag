![景文智核](docs/images/cover.svg)

# 景文智核 · 有来源的知识库问答

上传 PDF、Markdown 或 TXT，把散落的文档变成 **可检索、可追溯、可选接入大模型** 的问答入口。

`Python` · `FastAPI` · `scikit-learn` · `TF-IDF` · `SQLAlchemy` · `SQLite` · `OpenAI-compatible API`

[运行演示](docs/DEMO.md) · [架构与技术取舍](docs/ARCHITECTURE.md) · [API 文档](docs/API.md) · [个人主页](https://github.com/SHAAY191441990)

## 先看效果

![知识库检索、回答与来源](docs/images/02-grounded-answer.png)

**真实运行截图**：上传仓库自带的售后政策，检索“退货时限”和“退款时间”。本次截图使用**本地检索模式**：明确返回相关原文和来源，不把它伪装成大模型生成回答。填写自己的模型配置后，可以切换到检索增强生成。

<details>
<summary>查看更多截图：工作台、展开来源证据</summary>

![文档工作台](docs/images/01-workspace.png)

![展开原文证据与相关度](docs/images/03-source-evidence.png)

</details>

## 项目关注的事情

企业知识问答除了“能回答”，还需要知道回答从哪来、资料是否入库、失败如何定位、数据如何保留。这个项目把文档上传、解析、切片、检索、可选生成、来源展示与持久化串成一个轻量的完整原型。

| 能力 | 当前实现 | 代码入口 |
|---|---|---|
| 文档入库 | PDF/MD/TXT 解析，段落切分，长段滑窗 | [rag.py](app/rag.py) |
| 中文检索 | 字符 2～4 gram TF-IDF、余弦相似度、Top-3 | [search()](app/rag.py) |
| 可选生成 | 基于召回资料调用 OpenAI 兼容接口；未填密钥返回原文 | [answer()](app/rag.py) |
| 可追溯结果 | 来源文件、片段编号、原文、相关度分数 | [前端](web/index.html) |
| 数据管理 | 文档列表/删除、切片快照备份/恢复、重启重建索引 | [main.py](app/main.py) |
| 工程接口 | 异步上传任务状态、业务错误码、request_id、健康探针 | [main.py](app/main.py) |
| 持久化 | SQLAlchemy + SQLite；本地文件存储接口抽象 | [db.py](app/db.py) / [storage.py](app/storage.py) |

## 数据流

```mermaid
flowchart LR
    F[PDF / MD / TXT] --> P[解析与切片]
    P --> DB[(SQLAlchemy / SQLite)]
    P --> I[字符级 TF-IDF 索引]
    Q[用户问题] --> S[余弦相似度 Top-3]
    I --> S
    S --> K{是否配置模型}
    K -->|否| T[相关原文 + 来源]
    K -->|是| L[OpenAI 兼容 LLM]
    L --> A[回答 + 来源证据]
```

当前实现是 **TF-IDF 检索基线**，没有使用 BGE、向量数据库或 Reranker。这让它无需下载 Embedding 模型也可运行；语义匹配能力和规模上限则是明确的后续改进点。

## 5 分钟本地启动

建议 Python 3.12；不需要 GPU、模型密钥或额外数据库服务。

```powershell
git clone https://github.com/SHAAY191441990/jingwen-rag.git
cd jingwen-rag
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
Copy-Item .env.example .env
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8001
```

打开 [本地工作台](http://127.0.0.1:8001)，上传 `sample_docs/售后政策.md`，提问：`商品签收后几天内可以退货？退款需要多久？`。界面应显示“七天内”和“三个工作日”的相关原文，点击来源可展开证据。

以上命令使用 PowerShell；macOS/Linux 将解释器路径替换为 `.venv/bin/python`，复制配置使用 `cp .env.example .env`。如果与数据通达同时启动，保留本项目的 8001 端口即可。

### 接入自己的模型

在 `.env` 中设置以下变量并重启服务：

```dotenv
LLM_API_KEY=
LLM_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1
LLM_MODEL=qwen-plus
```

`LLM_API_KEY` 为空时只运行本地解析和检索；配置模型后，命中的文档片段和问题会发送到所配置的模型服务。是否使用远程模型由使用者自行配置。

## 工程验证

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

**49 项测试通过**：覆盖解析切片、中文检索、无模型降级、模型 HTTP 替身、文档管理、持久化、文件存储、异步上传、备份恢复、上传校验和接口错误处理。测试使用临时目录与模型替身，不依赖真实模型密钥。GitHub Actions 配置会在提交时执行该测试集。

## 当前边界与下一步

这是面向企业文档场景的 **RAG MVP**，适合学习、演示和小规模验证。当前没有用户登录、租户隔离或权限过滤；上传任务表是单进程内存态；索引在内存中并在更新时重建；PDF 依赖文本提取，不含 OCR；备份接口导出的是切片快照，不包含原始文档文件。PostgreSQL 和对象存储属于可扩展接口方向，本次只验证了 SQLite + 本地存储。

下一步可以围绕语义召回、检索评测、权限隔离、持久任务队列和并发更新设计逐项推进。[架构文档](docs/ARCHITECTURE.md) 记录了当前做法与取舍。
