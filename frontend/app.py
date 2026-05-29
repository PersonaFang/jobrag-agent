# frontend/app.py
"""
Streamlit 前端主界面
🌰 类比：这是整个应用的「门面」，用户直接看到和操作的界面
         Streamlit 特点：纯 Python 写前端，不需要学 HTML/CSS/JS
         每次用户操作（点按钮、输入文字）都会重新运行整个脚本，
         通过 st.session_state 在多次运行之间保存状态

功能：
    - 侧边栏：文件上传（JD + 简历）、检索策略选择、快捷问题按钮
    - 主区域：多轮对话界面（类似 ChatGPT 风格）
    - 右侧栏：文档统计、清除历史、导出报告
"""
import os
import sys
import time

import streamlit as st

# 把项目根目录加入系统路径，方便导入 backend 包
# 🌰 类比：告诉 Python「去哪里找我要用的工具箱」
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from backend.document_loader import load_document, split_documents
from backend.vectorstore import create_vectorstore
from backend.retriever import (
    create_hybrid_retriever,
    create_multi_query_retriever,
    create_basic_retriever,
)
from backend.agent import create_agent, run_analysis
from backend.memory import session_manager

# ============================================================
# 环境变量配置（兼容本地 .env 和 Streamlit Cloud Secrets）
# 🌰 类比：在家用房门钥匙，在公司用工卡——两套方式，同一目的
# ============================================================
def _setup_env():
    """从 Streamlit Secrets 或本地环境变量读取 API Key，写入 os.environ。"""
    try:
        # 优先从 Streamlit Cloud Secrets 读取（云端部署）
        api_key = st.secrets.get("DASHSCOPE_API_KEY", "")
        if api_key:
            os.environ["DASHSCOPE_API_KEY"] = api_key
    except Exception:
        pass  # 非 Streamlit Secrets 环境，忽略

    # 本地 .env 兜底（已由 dotenv 在 agent.py 中 load_dotenv() 加载）


_setup_env()

# ============================================================
# 页面基础配置（必须是第一个 Streamlit 调用）
# ============================================================
st.set_page_config(
    page_title="JobRAG Agent - 智能简历匹配分析",
    page_icon="🤖",
    layout="wide",                    # 宽屏布局，充分利用屏幕
    initial_sidebar_state="expanded"  # 默认展开侧边栏
)

# ============================================================
# 自定义 CSS 样式
# ============================================================
st.markdown("""
<style>
    /* 主标题渐变色 */
    .main-title {
        font-size: 2.2rem;
        font-weight: bold;
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0;
    }
    /* 分析结果卡片左边框 */
    .result-card {
        background: #f8f9fa;
        border-left: 4px solid #667eea;
        padding: 1rem;
        border-radius: 8px;
        margin: 1rem 0;
    }
    /* 隐藏 Streamlit 默认的 footer */
    footer { visibility: hidden; }
    /* 聊天消息区域最大高度 */
    .chat-container { max-height: 500px; overflow-y: auto; }
</style>
""", unsafe_allow_html=True)

# ============================================================
# 初始化 Session State（必须在 main() 之前，页面加载时就执行）
# 🌰 类比：Session State 就像浏览器「标签页的临时记忆」
#          关掉标签页清空，但同一页面操作过程中保持不变
# ============================================================
_STATE_DEFAULTS = {
    "agent": None,              # LangGraph Agent 实例
    "session_id": None,         # 当前会话 ID
    "chat_history": [],         # 对话历史（用于前端显示）
    "files_loaded": False,      # 是否已完成文件处理
    "jd_chunks": None,          # JD 文档块（BM25 需要全量 chunks）
    "resume_chunks": None,      # 简历文档块
    "jd_chunk_count": 0,        # JD 块数量（用于统计显示）
    "resume_chunk_count": 0,    # 简历块数量
    "jd_name": "",              # JD 文件名
    "resume_name": "",          # 简历文件名
    "quick_query": None,        # 快捷问题（点击快捷按钮时设置）
    "processing_error": None,   # 处理错误信息（用于显示错误提示）
}

for key, default_val in _STATE_DEFAULTS.items():
    if key not in st.session_state:
        st.session_state[key] = default_val


# ============================================================
# 核心功能函数
# ============================================================

def process_files(
    jd_file,
    resume_file,
    chunk_size: int,
    retriever_type: str,
    top_k: int
) -> None:
    """
    处理上传的文件：解析 → 切块 → 向量化 → 建检索器 → 初始化 Agent。

    🌰 就像「开工前的准备工作」：
        1. 保存文件（翻译官：把PDF变文字）
        2. 切块（把长文章切成小段）
        3. 向量化（把文字转成数学坐标）
        4. 建索引（建图书馆目录）
        5. 装备Agent（给HR助理发两本手册）

    参数:
        jd_file       : Streamlit UploadedFile 对象（JD 文件）
        resume_file   : Streamlit UploadedFile 对象（简历文件）
        chunk_size    (int): 文档切块大小
        retriever_type (str): 检索策略名称
        top_k         (int): 检索返回文档数量
    """
    with st.sidebar:
        progress_bar = st.progress(0)
        status_text = st.empty()

        try:
            # ---- Step 1: 保存上传文件到本地 ----
            status_text.text("📥 保存文件...")
            progress_bar.progress(10)

            uploads_dir = "uploads"
            os.makedirs(uploads_dir, exist_ok=True)

            # 写入 JD 文件
            jd_path = os.path.join(uploads_dir, jd_file.name)
            with open(jd_path, "wb") as f:
                f.write(jd_file.getbuffer())

            # 写入简历文件
            resume_path = os.path.join(uploads_dir, resume_file.name)
            with open(resume_path, "wb") as f:
                f.write(resume_file.getbuffer())

            # ---- Step 2: 解析文档 ----
            status_text.text("📄 解析文档...")
            progress_bar.progress(25)

            jd_docs = load_document(jd_path)
            resume_docs = load_document(resume_path)

            if not jd_docs:
                raise ValueError("JD 文件解析结果为空，请检查文件内容")
            if not resume_docs:
                raise ValueError("简历文件解析结果为空，请检查文件内容")

            # ---- Step 3: 文档切块 ----
            status_text.text("✂️  文档切块...")
            progress_bar.progress(40)

            jd_chunks = split_documents(jd_docs, chunk_size=chunk_size)
            resume_chunks = split_documents(resume_docs, chunk_size=chunk_size)

            # 保存到 session state（BM25 需要原始 chunks）
            st.session_state.jd_chunks = jd_chunks
            st.session_state.resume_chunks = resume_chunks
            st.session_state.jd_chunk_count = len(jd_chunks)
            st.session_state.resume_chunk_count = len(resume_chunks)

            # ---- Step 4: 向量化 ----
            status_text.text("🔢 向量化处理（最慢的一步，请耐心等待约 10-30 秒）...")
            progress_bar.progress(55)

            jd_vectorstore = create_vectorstore(
                jd_chunks,
                store_type="faiss",
                persist_dir="./vectordb/jd"
            )
            resume_vectorstore = create_vectorstore(
                resume_chunks,
                store_type="faiss",
                persist_dir="./vectordb/resume"
            )

            # ---- Step 5: 创建检索器 ----
            status_text.text("🔍 配置检索策略...")
            progress_bar.progress(75)

            if retriever_type == "混合检索 (推荐)":
                jd_retriever = create_hybrid_retriever(jd_vectorstore, jd_chunks, k=top_k)
                resume_retriever = create_hybrid_retriever(resume_vectorstore, resume_chunks, k=top_k)

            elif retriever_type == "多角度检索":
                jd_retriever = create_multi_query_retriever(jd_vectorstore, k=top_k)
                resume_retriever = create_multi_query_retriever(resume_vectorstore, k=top_k)

            else:  # 基础向量检索
                jd_retriever = create_basic_retriever(jd_vectorstore, k=top_k)
                resume_retriever = create_basic_retriever(resume_vectorstore, k=top_k)

            # ---- Step 6: 创建 Agent ----
            status_text.text("🤖 初始化 Agent...")
            progress_bar.progress(90)

            agent = create_agent(jd_retriever, resume_retriever)

            # 创建新会话
            session_id = session_manager.create_session(
                jd_file.name,
                resume_file.name
            )

            # 全部保存到 session state
            st.session_state.agent = agent
            st.session_state.session_id = session_id
            st.session_state.files_loaded = True
            st.session_state.jd_name = jd_file.name
            st.session_state.resume_name = resume_file.name
            st.session_state.chat_history = []          # 清空旧对话
            st.session_state.processing_error = None

            progress_bar.progress(100)
            status_text.text("✅ 全部完成！")
            time.sleep(0.8)
            progress_bar.empty()
            status_text.empty()

            # 触发页面刷新，更新侧边栏状态显示
            st.rerun()

        except Exception as e:
            error_msg = str(e)
            st.session_state.processing_error = error_msg
            st.error(f"处理失败：{error_msg}")
            progress_bar.empty()
            status_text.empty()


def handle_chat(user_input: str) -> None:
    """
    处理用户输入，调用 Agent 分析，更新对话历史并刷新页面。

    参数:
        user_input (str): 用户输入的问题文本

    🌰 类比：接待员收到客户问题 → 转给HR助理分析 → 把回复展示给客户
    """
    if not user_input.strip():
        return

    # 1. 记录用户消息（立即更新UI，让用户看到自己的问题）
    st.session_state.chat_history.append({
        "role": "user",
        "content": user_input
    })

    try:
        session_manager.add_message(
            st.session_state.session_id, "user", user_input
        )
    except Exception:
        pass  # 会话记录失败不影响主流程

    # 2. 调用 Agent 分析（显示 loading 动画）
    with st.spinner("🤖 Agent 正在分析（可能需要 15-40 秒）..."):
        try:
            response = run_analysis(
                agent=st.session_state.agent,
                query=user_input,
                session_id=st.session_state.session_id
            )
        except Exception as e:
            response = f"分析出错：{str(e)}\n\n请检查 API Key 配置或网络连接后重试。"

    # 3. 记录 Agent 回复
    st.session_state.chat_history.append({
        "role": "assistant",
        "content": response
    })

    try:
        session_manager.add_message(
            st.session_state.session_id, "assistant", response
        )
        session_manager.save_session(st.session_state.session_id)
    except Exception:
        pass  # 保存失败不影响主流程

    # 4. 刷新页面显示最新对话
    st.rerun()


def generate_report() -> str:
    """
    将对话历史转换为 Markdown 格式的分析报告，供用户下载。

    返回:
        str: Markdown 格式的报告文本

    🌰 类比：把HR和面试官的讨论整理成「候选人评估报告」归档
    """
    now = time.strftime("%Y-%m-%d %H:%M:%S")

    report = f"""# JobRAG Agent 分析报告

**生成时间：** {now}
**JD 文件：** {st.session_state.get("jd_name", "N/A")}
**简历文件：** {st.session_state.get("resume_name", "N/A")}
**对话轮次：** {len([m for m in st.session_state.chat_history if m["role"] == "user"])}

---

## 分析对话记录

"""
    for msg in st.session_state.chat_history:
        if msg["role"] == "user":
            report += f"### 👤 提问\n\n{msg['content']}\n\n"
        else:
            report += f"### 🤖 Agent 分析\n\n{msg['content']}\n\n---\n\n"

    report += "\n\n---\n*本报告由 JobRAG Agent 自动生成 | Powered by LangGraph + RAG*"
    return report


# ============================================================
# 主界面布局
# ============================================================

def main():
    """Streamlit 主界面入口函数。"""

    # ---- 页面标题 ----
    st.markdown('<div class="main-title">🤖 JobRAG Agent</div>', unsafe_allow_html=True)
    st.markdown("**智能简历 × JD 匹配分析系统** | Powered by LangGraph + RAG")
    st.divider()

    # ============================================================
    # 侧边栏：文件上传 + 配置
    # ============================================================
    with st.sidebar:
        st.header("📁 第一步：上传文件")

        # 上传 JD
        st.subheader("📋 职位描述 (JD)")
        jd_file = st.file_uploader(
            "上传 JD 文件",
            type=["pdf", "docx"],
            key="jd_uploader",
            help="支持 PDF 和 Word (.docx) 格式"
        )

        # 上传简历
        st.subheader("📄 候选人简历")
        resume_file = st.file_uploader(
            "上传简历文件",
            type=["pdf", "docx"],
            key="resume_uploader",
            help="支持 PDF 和 Word (.docx) 格式"
        )

        # 高级设置（折叠展示，减少视觉干扰）
        with st.expander("⚙️ 高级设置"):
            retriever_type = st.selectbox(
                "检索策略",
                options=["混合检索 (推荐)", "多角度检索", "基础向量检索"],
                index=0,
                help=(
                    "混合检索：向量语义 + BM25 关键词，效果最好（推荐）\n"
                    "多角度检索：自动扩写问题，召回率高但消耗更多 Token\n"
                    "基础向量检索：简单快速，适合轻量场景"
                )
            )
            chunk_size = st.slider(
                "文档切块大小（字符数）",
                min_value=200,
                max_value=1000,
                value=500,
                step=50,
                help="每个文档块的最大字符数，越小越精准但块数越多"
            )
            top_k = st.slider(
                "检索结果数量 (k)",
                min_value=2,
                max_value=8,
                value=4,
                help="每次检索返回的文档块数量，影响 Agent 的上下文丰富程度"
            )

        st.divider()

        # 处理文件按钮
        process_btn = st.button(
            "🚀 开始处理文件",
            disabled=(jd_file is None or resume_file is None),
            use_container_width=True,
            type="primary",
            help="需要同时上传 JD 和简历才能开始处理"
        )

        if process_btn and jd_file and resume_file:
            process_files(jd_file, resume_file, chunk_size, retriever_type, top_k)

        # 状态显示
        if st.session_state.files_loaded:
            st.success("✅ 文件已处理，可开始分析！")
            st.info(
                f"📋 JD：{st.session_state.jd_name}\n\n"
                f"📄 简历：{st.session_state.resume_name}"
            )
        elif st.session_state.processing_error:
            st.error(f"上次处理失败：{st.session_state.processing_error}")

        st.divider()

        # 快捷问题按钮
        st.subheader("⚡ 快捷分析")
        quick_questions = [
            "📊 请给出整体匹配度评分（1-10分）",
            "🔧 详细对比双方的技术栈",
            "📈 候选人有几年相关工作经验？",
            "🎓 学历背景是否符合要求？",
            "💡 是否推荐安排面试？请给出理由",
        ]

        for question in quick_questions:
            if st.button(
                question,
                use_container_width=True,
                disabled=not st.session_state.files_loaded,
                key=f"quick_{question[:10]}"
            ):
                st.session_state.quick_query = question
                st.rerun()

    # ============================================================
    # 主区域：对话界面 + 统计信息
    # ============================================================
    col_chat, col_stats = st.columns([2, 1])

    # ---- 对话区域 ----
    with col_chat:
        st.subheader("💬 分析对话")

        # 对话消息展示容器
        chat_container = st.container(height=480)
        with chat_container:
            if not st.session_state.chat_history:
                if st.session_state.files_loaded:
                    st.info("文件已就绪，请在下方输入问题或点击左侧快捷分析按钮开始！")
                else:
                    st.info("👆 请先在左侧上传 JD 和简历文件，处理完成后开始分析。")
            else:
                # 渲染对话历史
                for message in st.session_state.chat_history:
                    with st.chat_message(message["role"]):
                        st.markdown(message["content"])

        # 处理快捷问题（在 chat_input 之前处理，避免冲突）
        pending_query = st.session_state.quick_query
        if pending_query:
            st.session_state.quick_query = None
            handle_chat(pending_query)  # 会调用 st.rerun()，不会继续执行

        # 输入框（files_loaded 为 False 时禁用）
        user_input = st.chat_input(
            placeholder="请输入分析问题，例如：这个候选人适合这个岗位吗？",
            disabled=not st.session_state.files_loaded
        )

        if user_input and st.session_state.files_loaded:
            handle_chat(user_input)

    # ---- 统计信息区域 ----
    with col_stats:
        st.subheader("📊 分析摘要")

        if st.session_state.files_loaded:
            # 文档统计指标
            col_m1, col_m2 = st.columns(2)
            with col_m1:
                st.metric(
                    "JD 文档块",
                    st.session_state.jd_chunk_count,
                    help="JD 被切分成的文档块数量"
                )
            with col_m2:
                st.metric(
                    "简历文档块",
                    st.session_state.resume_chunk_count,
                    help="简历被切分成的文档块数量"
                )

            user_msg_count = len([
                m for m in st.session_state.chat_history
                if m["role"] == "user"
            ])
            st.metric("对话轮次", user_msg_count)

            st.divider()

            # 操作按钮
            if st.button("🗑️ 清除对话历史", use_container_width=True):
                st.session_state.chat_history = []
                st.rerun()

            if st.button("🔄 重新上传文件", use_container_width=True):
                # 重置所有状态
                for key, default_val in _STATE_DEFAULTS.items():
                    st.session_state[key] = default_val
                st.rerun()

            # 导出报告（有对话记录时才显示）
            if st.session_state.chat_history:
                st.divider()
                report_content = generate_report()
                st.download_button(
                    label="📥 导出分析报告 (.md)",
                    data=report_content,
                    file_name=f"jobrag_report_{time.strftime('%Y%m%d_%H%M%S')}.md",
                    mime="text/markdown",
                    use_container_width=True,
                    help="将对话历史导出为 Markdown 格式的分析报告"
                )

        else:
            st.info("文件处理完成后，这里将显示文档统计和操作按钮。")

        # 系统信息（始终显示）
        st.divider()
        with st.expander("ℹ️ 系统信息"):
            st.markdown("""
**技术栈：**
- 🧠 LLM：通义千问 qwen-plus
- 📐 Embedding：text-embedding-v2
- 🗄️ 向量库：FAISS
- 🔍 检索：混合检索（向量 + BM25）
- 🤖 Agent：LangGraph ReAct

**使用说明：**
1. 上传 JD 和简历（PDF/DOCX）
2. 点击「开始处理文件」
3. 等待向量化完成（10-30秒）
4. 输入问题或使用快捷按钮分析
""")


# ============================================================
# 程序入口
# ============================================================
if __name__ == "__main__":
    main()
