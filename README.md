# TechHub Multi-Agent Customer Support

基于 LangChain、LangGraph、Qwen、MySQL、Redis 和 Qdrant 的电商客服多 Agent 系统。Supervisor 负责意图识别、HITL 身份验证和任务调度；SQL Agent 处理订单与消费分析；Documentation Agent 通过向量召回和 CrossEncoder Rerank 回答商品及政策问题。

## 核心能力

- LangGraph 状态工作流与人工身份验证
- SQL 只读查询、语法校验、表白名单和结果限流
- Qdrant RAG、元数据过滤和 CrossEncoder 精排
- Redis 最近 8 轮会话记忆与永久偏好画像
- Qdrant 渐进式摘要、语义检索和时间衰减
- LangSmith 可选链路追踪

## 项目结构

```text
agents/                         Agent 定义与 Supervisor 编排
tools/                          SQL、RAG、Redis、Qdrant 工具
deployments/                    唯一 LangGraph 部署入口
data/documents/                 商品与政策演示文档
data/structured/techhub.db      匿名化演示数据源
data/data_generation/           MySQL 迁移与 Qdrant 索引脚本
data/mysql-init/                MySQL 初始化脚本
config.py                       全局配置
docker-compose.yml              MySQL、Redis、Qdrant
langgraph.json                  LangGraph 应用配置
```

## 本地启动

要求：Python 3.13、[uv](https://docs.astral.sh/uv/) 和 Docker。

```powershell
git clone https://github.com/MakerandCreator/muti-agent.git
cd muti-agent

Copy-Item .env.example .env
# 编辑 .env，至少填写 Qwen API Key、兼容接口地址和本地数据库密码

uv sync
docker compose up -d

uv run python data/data_generation/migrate_sqlite_to_mysql.py
uv run python data/data_generation/build_vectorstore.py
uv run --env-file .env langgraph dev --port 2025
```

终端会输出 LangSmith Studio 地址。服务健康检查地址为 `http://127.0.0.1:2025/ok`。匿名演示账户可使用 `customer001@example.com`；仓库中的姓名、邮箱和电话均为虚构数据。

## LangSmith

默认关闭追踪。需要观测调用链时，在 `.env` 中设置：

```dotenv
LANGSMITH_TRACING="true"
LANGSMITH_API_KEY="your-langsmith-api-key"
```

生产流量建议通过 `LANGSMITH_TRACING_SAMPLING_RATE` 设置采样率。

## 安全说明

- `.env`、运行日志、缓存、Redis/Qdrant 本地数据均被 Git 忽略。
- 不要提交真实 API Key、数据库密码、客户数据或 LangSmith Trace 导出文件。
- SQL Agent 应始终使用 `SQL_AGENT_DATABASE_URL` 指向只读账号。
- 公网部署前应更换 `.env.example` 中的所有示例密码，并通过云端 Secret Manager 注入。
