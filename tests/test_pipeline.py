# tests/test_pipeline.py
"""
端到端测试脚本
🌰 类比：「试车」，确保每个零件都正常工作后再对外开放
         不需要启动前端，直接在命令行测试整个后端流程

测试覆盖：
    1. test_document_split()   - 文档切块
    2. test_vectorstore()      - 向量化存储
    3. test_retriever()        - 检索功能
    4. test_agent()            - Agent 完整分析
    5. test_full_pipeline()    - 端到端完整流程

运行方式：
    # 确保已配置 .env 文件中的 DASHSCOPE_API_KEY
    python tests/test_pipeline.py
"""
import os
import sys
import shutil

# 把项目根目录加入系统路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dotenv import load_dotenv

load_dotenv()  # 加载 .env 文件中的 API Key


# ============================================================
# 测试数据（模拟真实简历和JD，无需真实文件）
# ============================================================

MOCK_JD_CONTENT = """
职位：高级Python后端工程师

岗位职责：
1. 负责公司核心业务系统的后端开发与维护
2. 参与AI/LLM 应用的设计与实现
3. 主导 RAG 系统的技术选型和架构设计
4. 代码审查和技术分享

岗位要求：
1. 本科及以上学历，计算机相关专业
2. 3年以上Python开发经验
3. 熟练掌握 FastAPI 或 Django 框架
4. 有 LLM 应用开发经验（LangChain/LlamaIndex）者优先
5. 熟悉 Docker、Kubernetes 容器化部署
6. 有大规模分布式系统设计经验

技术要求：
- Python 3.8+，熟悉异步编程
- 数据库：PostgreSQL、Redis
- 消息队列：RabbitMQ 或 Kafka

薪资范围：25k-40k + 期权
工作地点：上海（支持部分远程）
"""

MOCK_RESUME_CONTENT = """
张三 | Python 高级工程师
邮箱: zhangsan@example.com | 电话: 138-xxxx-xxxx

教育背景：
复旦大学 | 计算机科学与技术 | 本科 | 2020年毕业

工作经历：

公司B（2023.07 - 至今）| 高级后端工程师
- 主导设计并实现基于 RAG 的企业知识库系统，支持10万+文档检索
- 使用 LangChain + LangGraph 开发多 Agent 协作系统
- 搭建 FAISS + Elasticsearch 混合检索架构，检索精准率提升 35%
- 负责 LLM 接口封装，支持 OpenAI GPT-4、Claude 等多模型切换

公司A（2020.07 - 2023.06）| Python 后端工程师
- 负责 FastAPI 微服务开发，日均请求量 100万+
- 参与 Docker + K8s 容器化改造，部署效率提升 60%
- 使用 Celery + RabbitMQ 实现异步任务处理
- PostgreSQL 性能优化，核心查询响应时间降低 40%

技术栈：
语言: Python 3.10+, SQL
框架: FastAPI, Django, LangChain, LangGraph
数据库: PostgreSQL, Redis, Elasticsearch
运维: Docker, Kubernetes, GitHub Actions
AI: OpenAI API, LangChain, FAISS, RAG 系统开发

证书：
- AWS Certified Developer – Associate（2023）
"""

TEST_VECTORDB_DIR = "./test_vectordb"


# ============================================================
# 独立测试函数
# ============================================================

def test_document_split():
    """测试文档切块功能。"""
    print("\n" + "=" * 50)
    print("🧪 测试1：文档切块")
    print("=" * 50)

    from langchain.schema import Document
    from backend.document_loader import split_documents

    # 创建模拟 Document 对象（跳过真实文件解析）
    jd_docs = [Document(
        page_content=MOCK_JD_CONTENT,
        metadata={"source": "mock_jd.txt", "page": 0}
    )]
    resume_docs = [Document(
        page_content=MOCK_RESUME_CONTENT,
        metadata={"source": "mock_resume.txt", "page": 0}
    )]

    # 切块
    jd_chunks = split_documents(jd_docs, chunk_size=200, chunk_overlap=30)
    resume_chunks = split_documents(resume_docs, chunk_size=200, chunk_overlap=30)

    # 断言
    assert len(jd_chunks) > 0, "❌ JD 切块结果为空！"
    assert len(resume_chunks) > 0, "❌ 简历切块结果为空！"
    assert all(
        len(c.page_content) <= 300
        for c in jd_chunks
    ), "❌ 存在超长 chunk！"

    print(f"✅ 切块测试通过：JD={len(jd_chunks)} 块，简历={len(resume_chunks)} 块")
    return jd_chunks, resume_chunks


def test_vectorstore(jd_chunks, resume_chunks):
    """测试向量化存储功能。"""
    print("\n" + "=" * 50)
    print("🧪 测试2：向量化存储")
    print("=" * 50)

    from backend.vectorstore import create_vectorstore, load_vectorstore

    # 创建向量库
    jd_vs = create_vectorstore(
        jd_chunks,
        store_type="faiss",
        persist_dir=f"{TEST_VECTORDB_DIR}/jd"
    )
    resume_vs = create_vectorstore(
        resume_chunks,
        store_type="faiss",
        persist_dir=f"{TEST_VECTORDB_DIR}/resume"
    )

    assert jd_vs is not None, "❌ JD 向量库创建失败！"
    assert resume_vs is not None, "❌ 简历向量库创建失败！"

    # 测试加载
    loaded_jd_vs = load_vectorstore(
        store_type="faiss",
        persist_dir=f"{TEST_VECTORDB_DIR}/jd"
    )
    assert loaded_jd_vs is not None, "❌ 向量库加载失败！"

    print("✅ 向量化测试通过（创建 + 加载）")
    return jd_vs, resume_vs


def test_retriever(jd_vs, resume_vs, jd_chunks, resume_chunks):
    """测试检索功能（三种策略）。"""
    print("\n" + "=" * 50)
    print("🧪 测试3：检索功能")
    print("=" * 50)

    from backend.retriever import (
        create_basic_retriever,
        create_hybrid_retriever,
        retrieve_relevant_docs,
    )

    # 测试基础检索
    basic_retriever = create_basic_retriever(jd_vs, k=2)
    basic_docs = retrieve_relevant_docs(basic_retriever, "Python经验要求")
    assert len(basic_docs) > 0, "❌ 基础检索结果为空！"
    print(f"   基础检索：返回 {len(basic_docs)} 个结果 ✓")

    # 测试混合检索
    hybrid_retriever = create_hybrid_retriever(resume_vs, resume_chunks, k=3)
    hybrid_docs = retrieve_relevant_docs(hybrid_retriever, "工作经历和技术栈")
    assert len(hybrid_docs) > 0, "❌ 混合检索结果为空！"
    print(f"   混合检索：返回 {len(hybrid_docs)} 个结果 ✓")

    print("✅ 检索测试通过（基础 + 混合）")
    return hybrid_retriever, create_hybrid_retriever(jd_vs, jd_chunks, k=3)


def test_agent(jd_retriever, resume_retriever):
    """测试 LangGraph ReAct Agent 完整分析流程。"""
    print("\n" + "=" * 50)
    print("🧪 测试4：Agent 分析")
    print("=" * 50)

    from backend.agent import create_agent, run_analysis

    # 创建 Agent
    agent = create_agent(jd_retriever, resume_retriever)
    assert agent is not None, "❌ Agent 创建失败！"

    # 执行分析（使用简短问题加快测试速度）
    print("\n⏳ 正在运行 Agent 分析（预计 20-40 秒）...")
    response = run_analysis(
        agent=agent,
        query="请快速分析这个候选人是否匹配这个后端工程师岗位，给出1-10分的评分和简要理由",
        session_id="test_session_001"
    )

    assert isinstance(response, str), "❌ Agent 返回类型错误，应为字符串！"
    assert len(response) > 30, f"❌ Agent 回复太短（{len(response)} 字符），可能出错！"

    print(f"\n✅ Agent 测试通过！回复长度：{len(response)} 字符")
    print("\nAgent 回复预览：")
    print("-" * 40)
    print(response[:400] + ("..." if len(response) > 400 else ""))
    print("-" * 40)

    # 测试多轮对话（验证记忆功能）
    print("\n⏳ 测试多轮对话记忆...")
    followup_response = run_analysis(
        agent=agent,
        query="根据刚才的分析，候选人在哪方面最突出？",
        session_id="test_session_001"  # 相同 session_id = 共享记忆
    )

    assert len(followup_response) > 20, "❌ 多轮对话记忆测试失败！"
    print(f"✅ 多轮对话测试通过！回复长度：{len(followup_response)} 字符")

    return agent


def test_session_manager():
    """测试会话管理器功能。"""
    print("\n" + "=" * 50)
    print("🧪 测试5：会话管理器")
    print("=" * 50)

    from backend.memory import SessionManager

    mgr = SessionManager(sessions_dir="./test_sessions")

    # 创建会话
    sid = mgr.create_session("jd.pdf", "resume.pdf")
    assert sid.startswith("session_"), f"❌ session_id 格式错误：{sid}"

    # 添加消息
    mgr.add_message(sid, "user", "候选人匹配吗？")
    mgr.add_message(sid, "assistant", "匹配度7/10")

    # 获取历史
    history = mgr.get_session_history(sid)
    assert len(history) == 2, f"❌ 历史记录数量错误：{len(history)}"
    assert history[0]["role"] == "user"
    assert history[1]["content"] == "匹配度7/10"

    # 保存和加载
    saved_path = mgr.save_session(sid)
    assert os.path.exists(saved_path), "❌ 会话文件保存失败！"

    new_mgr = SessionManager(sessions_dir="./test_sessions")
    result = new_mgr.load_session(sid)
    assert result is True, "❌ 会话加载失败！"
    loaded_history = new_mgr.get_session_history(sid)
    assert len(loaded_history) == 2, "❌ 加载后历史记录丢失！"

    # 清理测试目录
    if os.path.exists("./test_sessions"):
        shutil.rmtree("./test_sessions")

    print("✅ 会话管理器测试通过（创建/消息/保存/加载）")


# ============================================================
# 完整流程测试
# ============================================================

def test_full_pipeline():
    """运行所有测试，验证完整 Pipeline 可以正常工作。"""

    print("=" * 60)
    print("🧪 JobRAG Agent 完整流程测试")
    print("=" * 60)

    # 检查 API Key
    api_key = os.getenv("DASHSCOPE_API_KEY", "")
    if not api_key or api_key.startswith("sk-your"):
        print("\n❌ 未配置有效的 DASHSCOPE_API_KEY！")
        print("   请在 .env 文件中设置：DASHSCOPE_API_KEY=sk-xxxx")
        print("   获取地址：https://dashscope.console.aliyun.com/apiKey")
        print("   然后重新运行：python tests/test_pipeline.py")
        sys.exit(1)

    print(f"\n✅ API Key 已配置（前12位：{api_key[:12]}...）")

    all_passed = True

    try:
        # 测试1：切块
        jd_chunks, resume_chunks = test_document_split()

        # 测试2：向量化
        jd_vs, resume_vs = test_vectorstore(jd_chunks, resume_chunks)

        # 测试3：检索
        resume_retriever, jd_retriever = test_retriever(
            jd_vs, resume_vs, jd_chunks, resume_chunks
        )

        # 测试4：Agent
        test_agent(jd_retriever, resume_retriever)

        # 测试5：会话管理
        test_session_manager()

    except AssertionError as e:
        print(f"\n❌ 测试断言失败：{e}")
        all_passed = False
    except Exception as e:
        print(f"\n❌ 测试异常：{type(e).__name__}: {e}")
        import traceback
        traceback.print_exc()
        all_passed = False
    finally:
        # 清理测试产生的向量库文件
        if os.path.exists(TEST_VECTORDB_DIR):
            shutil.rmtree(TEST_VECTORDB_DIR)
            print(f"\n🧹 已清理测试向量库：{TEST_VECTORDB_DIR}")

    if all_passed:
        print("\n" + "=" * 60)
        print("🎉 所有测试通过！项目可以正常运行")
        print("=" * 60)
        print("\n📋 下一步：")
        print("   streamlit run frontend/app.py")
    else:
        print("\n" + "=" * 60)
        print("⚠️  部分测试未通过，请检查上方错误信息")
        print("=" * 60)
        sys.exit(1)


if __name__ == "__main__":
    test_full_pipeline()
