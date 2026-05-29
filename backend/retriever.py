# backend/retriever.py
"""
语义检索模块
🌰 类比：
    普通检索 → 关键词匹配（搜「Python」只找含「Python」的段落）
    语义检索 → 语义理解（搜「编程语言经验」也能找到含「Python/Java」的段落）

本模块实现三种检索策略，按场景选择最优方案：
    1. create_basic_retriever()    - 基础向量检索（快速，适合简单场景）
    2. create_multi_query_retriever() - 多角度检索（召回率高，消耗更多 Token）
    3. create_hybrid_retriever()   - 混合检索（最强，推荐写进简历！）
    4. retrieve_relevant_docs()    - 执行检索的统一入口
"""
from typing import List

from langchain.schema import Document
from langchain.retrievers import EnsembleRetriever        # 混合检索器：合并多个检索器
from langchain_community.retrievers import BM25Retriever  # BM25 关键词检索器
from langchain.retrievers.multi_query import MultiQueryRetriever  # 多角度检索器
from langchain_community.chat_models import ChatTongyi


def create_basic_retriever(vectorstore, k: int = 4):
    """
    基础向量检索器：通过余弦相似度找最相关的 k 个文档块。

    参数:
        vectorstore: FAISS 或 Chroma 向量库实例
        k (int): 返回最相关的文档块数量，默认 4

    返回:
        VectorStoreRetriever: LangChain 检索器实例

    🌰 类比：在图书馆「按相似度」找最相关的4本书
             给出一个主题，AI 找到坐标最近的4段文字
    """
    return vectorstore.as_retriever(
        search_type="similarity",    # 余弦相似度搜索（最常用）
        search_kwargs={"k": k}       # 返回 top-k 个结果
    )


def create_multi_query_retriever(vectorstore, llm=None, k: int = 3):
    """
    多角度检索器（高级功能，面试加分项）。

    原理：让 LLM 把你的问题改写成多个不同角度的问题，
         分别检索后合并结果并去重，大幅提升召回率。

    🌰 例子：
        你问："这个候选人有没有后端经验？"
        LLM 自动扩展为：
        → 1. "候选人的后端技术栈是什么？"
        → 2. "有哪些服务器端开发工作经历？"
        → 3. "Python/Java/Go 等后端语言使用经验？"
        分别检索后合并，召回率大幅提升！

    参数:
        vectorstore: 向量库实例
        llm: LLM 实例，用于改写问题（默认 qwen-plus）
        k (int): 每个扩写问题检索的文档数，默认 3

    返回:
        MultiQueryRetriever: 多角度检索器

    注意:
        会消耗额外 LLM Token（用于问题改写），成本略高于基础检索
    """
    if llm is None:
        llm = ChatTongyi(
            model="qwen-plus",
            temperature=0  # 确定性输出，避免问题改写随机化
        )

    base_retriever = vectorstore.as_retriever(search_kwargs={"k": k})

    multi_retriever = MultiQueryRetriever.from_llm(
        retriever=base_retriever,
        llm=llm
    )

    print("✅ Multi-Query 检索器创建完成")
    return multi_retriever


def create_hybrid_retriever(
    vectorstore,
    all_chunks: List[Document],
    k: int = 4,
    vector_weight: float = 0.5
):
    """
    混合检索器（最强方案，强烈推荐写进简历）。

    = 语义检索（向量相似度）+ 关键词检索（BM25）的组合

    🌰 类比：
        仅语义检索：理解意思，但可能漏掉精确关键词
                    搜「Python」可能只找到「编程语言」相关内容
        仅BM25检索：精确匹配关键词，但不理解语义
                    搜「编程经验」找不到只写了「Python开发」的简历
        混合检索：两者结合，既理解意思，又不漏关键词 ✅
                  就像找人时：既按「长相相似」找，又按「名字」找

    参数:
        vectorstore  : 向量库实例（用于语义检索）
        all_chunks   : 所有文档块列表（BM25 需要全量数据建索引）
        k            (int): 每个检索器返回的文档数，默认 4
        vector_weight (float): 向量检索权重，默认 0.5（各占50%）
                               语义质量好可调高此值（如 0.7）

    返回:
        EnsembleRetriever: 混合检索器，同时包含两种检索策略

    补充决策：
        BM25 使用默认分词（英文空格分词 + 中文字符级别），
        对中文简历效果略逊于英文，但已满足基本场景。
        如需更好的中文支持，可替换为 jieba 分词的 BM25 实现。
    """
    if not all_chunks:
        raise ValueError("all_chunks 不能为空，BM25 需要全量文档建索引")

    bm25_weight = round(1.0 - vector_weight, 2)

    # 1. 向量语义检索器
    # 🌰 就像「按语义相似度」在向量空间找最近邻居
    vector_retriever = vectorstore.as_retriever(
        search_kwargs={"k": k}
    )

    # 2. BM25 关键词检索器
    # 🌰 就像传统搜索引擎：词频越高、文档越短，得分越高
    # BM25 = Best Match 25，经典信息检索算法，无需 GPU，速度极快
    bm25_retriever = BM25Retriever.from_documents(all_chunks)
    bm25_retriever.k = k  # 设置返回数量

    # 3. 合并两个检索器（Reciprocal Rank Fusion 算法融合排名）
    hybrid_retriever = EnsembleRetriever(
        retrievers=[vector_retriever, bm25_retriever],
        weights=[vector_weight, bm25_weight]
        # 🌰 就像「口味(语义)」和「营养(关键词)」各占一定权重
    )

    print(f"✅ 混合检索器创建完成（向量 {int(vector_weight*100)}% + BM25 {int(bm25_weight*100)}%）")
    return hybrid_retriever


def retrieve_relevant_docs(retriever, query: str) -> List[Document]:
    """
    执行检索，返回与查询最相关的文档块列表。

    参数:
        retriever: 任意检索器实例（基础/多角度/混合均可）
        query (str): 用户的查询问题

    返回:
        List[Document]: 相关文档块列表

    🌰 例子：
        query  = "候选人有几年Python经验？"
        返回:  [简历中包含Python经验描述的4个段落]

    异常:
        RuntimeError: 检索过程中出错
    """
    print(f"\n🔍 正在检索：{query}")

    try:
        docs = retriever.invoke(query)

        print(f"📋 检索到 {len(docs)} 个相关段落：")
        for i, doc in enumerate(docs, 1):
            preview = doc.page_content[:80].replace("\n", " ")
            source = doc.metadata.get("source", "未知来源")
            print(f"  [{i}] {preview}... (来源: {source})")

        return docs

    except Exception as e:
        raise RuntimeError(f"检索失败：{str(e)}") from e
