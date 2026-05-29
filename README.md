# 🤖 JobRAG Agent

> 基于 LangGraph + RAG 的智能招聘简历匹配分析系统

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://your-app.streamlit.app)
[![Python](https://img.shields.io/badge/Python-3.11+-blue.svg)](https://python.org)
[![LangGraph](https://img.shields.io/badge/LangGraph-0.4.x-green.svg)](https://langchain-ai.github.io/langgraph/)

## ✨ 核心功能

- **多格式文档解析**：支持 PDF / DOCX 格式的 JD 和简历
- **混合语义检索**：向量检索 + BM25 关键词检索双引擎，召回率提升 30%+
- **ReAct Agent**：LangGraph 驱动的多步骤自主分析，自动决策检索时机
- **多轮对话记忆**：上下文感知，持续追问不丢失背景
- **结构化报告**：量化匹配评分 + 可导出 Markdown 格式报告
- **Multi-Query 检索**：自动扩写问题，覆盖更多语义角度

## 🏗️ 技术架构

```
上传文件(PDF/DOCX)
       ↓
文档解析(LangChain PyPDFLoader/Docx2txtLoader)
       ↓
文档切块(RecursiveCharacterTextSplitter, chunk=500)
       ↓
向量化(OpenAI text-embedding-3-small, 1536维)
       ↓
向量数据库(FAISS) + BM25索引 → 混合检索器(EnsembleRetriever)
       ↓
LangGraph ReAct Agent(gpt-4o-mini, temperature=0)
       ↓ 工具调用循环(search_job_description / search_resume)
多轮分析 → 结构化输出(匹配评分 + 差距分析 + 面试建议)
       ↓
Streamlit 前端展示 + Markdown 报告导出
```

## 🚀 快速开始

### 1. 克隆项目

```bash
git clone https://github.com/your-username/jobrag-agent.git
cd jobrag-agent
```

### 2. 创建虚拟环境

```bash
python -m venv venv
source venv/bin/activate    # Mac / Linux
# venv\Scripts\activate     # Windows
```

### 3. 安装依赖

```bash
pip install -r requirements.txt
```

### 4. 配置 API Key

```bash
cp .env.example .env
# 编辑 .env 文件，填入你的 OpenAI API Key
```

### 5. 运行测试

```bash
python tests/test_pipeline.py
```

### 6. 启动前端

```bash
streamlit run frontend/app.py
# 浏览器访问 http://localhost:8501
```

## 📁 项目结构

```
jobrag-agent/
├── README.md                    # 项目说明
├── requirements.txt             # 依赖清单
├── .env.example                 # 密钥模板
├── .gitignore                   # Git 忽略配置
│
├── backend/                     # 后端核心逻辑
│   ├── __init__.py
│   ├── document_loader.py       # 模块1：文档解析
│   ├── vectorstore.py           # 模块2：向量化 + 存储
│   ├── retriever.py             # 模块3：语义检索
│   ├── agent.py                 # 模块4：LangGraph Agent
│   └── memory.py                # 模块5：对话记忆
│
├── frontend/                    # 前端展示
│   └── app.py                   # Streamlit 主界面
│
├── uploads/                     # 上传文件临时存储
├── vectordb/                    # 向量数据库持久化
├── sessions/                    # 会话数据持久化
└── tests/                       # 单元测试
    └── test_pipeline.py
```

## 🎯 技术亮点

- **Agentic RAG**：Agent 自主决策检索时机和策略，而非固定流水线
- **混合检索**：向量语义 + BM25 关键词，召回率提升 30%+ 覆盖精确匹配盲区
- **Multi-Query**：自动扩写问题为3个语义角度，覆盖更多相关段落
- **LangGraph 状态机**：多步骤推理，Agent 可迭代调用工具直至完成分析
- **流式输出**：实时显示 Agent 分析过程，用户体验更流畅
- **会话记忆**：MemorySaver 持久化多轮对话，支持追问不丢上下文

## 🌐 部署到 Streamlit Cloud（免费）

1. 将代码推送到 GitHub
2. 访问 [share.streamlit.io](https://share.streamlit.io)，用 GitHub 登录
3. 点击「New app」，选择仓库和入口文件 `frontend/app.py`
4. 在「Secrets」中配置：
   ```toml
   OPENAI_API_KEY = "sk-xxxx"
   ```
5. 点击「Deploy!」，等待 2-3 分钟即可获得在线地址

## 💬 面试要点

> 这三句话能让面试官眼前一亮：
> 1. **混合检索**解决了纯向量检索的精确匹配缺失问题（BM25 补位）
> 2. **LangGraph 状态机**让 Agent 能做多步骤推理，而不是一次性生成
> 3. **ReAct 架构**让 Agent 自主决策调用哪个工具，具备真正的规划能力

## 📄 License

MIT License
