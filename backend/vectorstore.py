# backend/vectorstore.py
"""
向量化存储模块
🌰 类比：把文字转成「坐标」存入地图
         「Python开发」和「编程工程师」的坐标很近（语义相近）
         「Java开发」和「厨师」的坐标很远（语义无关）
         检索时就是：找离你的问题坐标「最近」的几段文字

功能：
    1. get_embeddings()      - 获取 Embedding 模型实例
    2. create_vectorstore()  - 将文档块向量化并建库
    3. load_vectorstore()    - 加载已保存的向量库（避免重复计算）
"""
import os
from typing import List, Optional

from langchain_community.vectorstores import FAISS, Chroma
from langchain_community.embeddings import DashScopeEmbeddings
from langchain.schema import Document


def get_embeddings(model: str = "text-embedding-v2") -> DashScopeEmbeddings:
    """
    获取 Embedding 模型（将文字转为向量的工具）。

    🌰 类比：Embedding 就像把文字翻译成「数学语言」
         "Python工程师" → [0.23, -0.87, 0.45, ... 共1536个数字]
         "编程开发者"   → [0.21, -0.85, 0.47, ... 共1536个数字]
         两组数字很接近 → AI知道这两个词意思相近！

    参数:
        model (str): DashScope Embedding 模型名称
                     text-embedding-v2：1536维，性价比高，中英文均优（推荐）
                     text-embedding-v3：最新版，效果更好但价格略高

    返回:
        DashScopeEmbeddings: LangChain 封装的通义千问 Embedding 实例

    补充决策：
        选用 text-embedding-v2，阿里云官方中文优化模型，
        对简历/JD这类中文结构化文本效果优于 OpenAI 小模型。
    """
    # 读取 API Key（兼容本地 .env 和 Streamlit Cloud Secrets）
    api_key = _get_dashscope_api_key()

    return DashScopeEmbeddings(
        model=model,
        dashscope_api_key=api_key,
    )


def create_vectorstore(
    chunks: List[Document],
    store_type: str = "faiss",
    persist_dir: str = "./vectordb"
) -> object:
    """
    将文档块向量化，创建向量数据库。

    🌰 整体流程类比（以FAISS为例）：
        1. 输入100个文字块（如简历各段落）
        2. Embedding模型把每块转成向量（数字坐标）
        3. FAISS建立「距离索引」（就像图书馆的分类目录）
        4. 保存到磁盘，下次直接加载不用重新计算

    参数:
        chunks     (List[Document]): split_documents() 返回的文档块
        store_type (str): 向量库类型
                          "faiss"  - 速度极快，纯内存索引，适合开发调试
                          "chroma" - 原生持久化，适合生产环境
        persist_dir (str): 向量库保存目录路径

    返回:
        向量库对象（FAISS 或 Chroma 实例），可直接用于创建检索器

    异常:
        ValueError: 不支持的 store_type
        RuntimeError: 向量化过程中出错
    """
    if not chunks:
        raise ValueError("文档块列表为空，无法创建向量库")

    embeddings = get_embeddings()
    os.makedirs(persist_dir, exist_ok=True)

    try:
        if store_type == "faiss":
            print(f"🔢 开始向量化 {len(chunks)} 个文档块（约需 10-30 秒，取决于网络）...")

            # FAISS: Facebook AI Similarity Search
            # 优点：速度极快，适合百万级向量；缺点：需手动保存
            vectorstore = FAISS.from_documents(
                documents=chunks,
                embedding=embeddings
            )

            # 保存到本地（下次直接加载，节省时间和费用）
            save_path = os.path.join(persist_dir, "faiss_index")
            vectorstore.save_local(save_path)
            print(f"💾 FAISS 向量库已保存到：{save_path}")

        elif store_type == "chroma":
            # Chroma: 原生支持持久化，生产环境推荐
            # 🌰 就像一个「带自动整理功能的书架」，随时可以增删查
            print(f"🔢 开始向量化 {len(chunks)} 个文档块（Chroma 持久化模式）...")

            vectorstore = Chroma.from_documents(
                documents=chunks,
                embedding=embeddings,
                persist_directory=persist_dir  # 自动持久化，无需手动保存
            )
            print(f"💾 Chroma 向量库已保存到：{persist_dir}")

        else:
            raise ValueError(
                f"不支持的向量库类型：{store_type}，"
                f"请选择 'faiss' 或 'chroma'"
            )

        print(f"✅ 向量库创建完成，共存储 {len(chunks)} 个向量")
        return vectorstore

    except ValueError:
        raise
    except Exception as e:
        raise RuntimeError(f"向量化失败：{str(e)}") from e


def load_vectorstore(
    store_type: str = "faiss",
    persist_dir: str = "./vectordb"
) -> Optional[object]:
    """
    加载已有向量库，避免重复向量化（节省时间和 API 费用）。

    🌰 类比：第一次建好了图书馆目录（向量库），
             以后直接查目录就行，不用每次给所有书重新贴标签

    参数:
        store_type  (str): "faiss" 或 "chroma"
        persist_dir (str): 向量库存储目录

    返回:
        向量库对象，如果未找到已有库则返回 None

    注意:
        FAISS 加载时必须设置 allow_dangerous_deserialization=True，
        因为 FAISS 使用 pickle 序列化，需要信任本地保存的文件。
    """
    embeddings = get_embeddings()

    try:
        if store_type == "faiss":
            save_path = os.path.join(persist_dir, "faiss_index")

            if os.path.exists(save_path):
                print(f"📂 加载已有 FAISS 向量库：{save_path}")
                # allow_dangerous_deserialization=True:
                # 🌰 类比：告诉程序「这个文件是我自己存的，我信任它」
                return FAISS.load_local(
                    save_path,
                    embeddings,
                    allow_dangerous_deserialization=True  # 必须显式声明信任本地文件
                )
            else:
                print(f"⚠️  未找到 FAISS 向量库（路径：{save_path}），请先调用 create_vectorstore()")
                return None

        elif store_type == "chroma":
            if os.path.exists(persist_dir) and os.listdir(persist_dir):
                print(f"📂 加载已有 Chroma 向量库：{persist_dir}")
                return Chroma(
                    persist_directory=persist_dir,
                    embedding_function=embeddings
                )
            else:
                print(f"⚠️  未找到 Chroma 向量库（路径：{persist_dir}），请先调用 create_vectorstore()")
                return None

        else:
            raise ValueError(f"不支持的向量库类型：{store_type}")

    except ValueError:
        raise
    except Exception as e:
        raise RuntimeError(f"加载向量库失败：{str(e)}") from e


def _get_dashscope_api_key() -> str:
    """
    内部工具函数：获取 DashScope（通义千问）API Key。
    兼容两种来源：
      1. Streamlit Cloud Secrets（云端部署）
      2. 本地 .env 文件（本地开发）

    🌰 类比：在家用房门钥匙，在公司用工卡刷门禁——两套方式，同一个目的
    """
    api_key = ""

    # 尝试从 Streamlit Secrets 获取（云端部署环境）
    try:
        import streamlit as st
        api_key = st.secrets.get("DASHSCOPE_API_KEY", "")
    except Exception:
        pass  # 非 Streamlit 环境，忽略错误

    # 回退到环境变量（本地 .env 或系统变量）
    if not api_key:
        api_key = os.getenv("DASHSCOPE_API_KEY", "")

    if not api_key:
        raise EnvironmentError(
            "未找到 DASHSCOPE_API_KEY！\n"
            "本地开发：请在 .env 文件中设置 DASHSCOPE_API_KEY=sk-xxx\n"
            "云端部署：请在 Streamlit Cloud Secrets 中设置\n"
            "获取地址：https://dashscope.console.aliyun.com"
        )

    return api_key
