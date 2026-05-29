# backend/document_loader.py
"""
文档解析模块
🌰 类比：就像一个「翻译官」，把 PDF/DOCX 这类人类看的文件
         翻译成程序能处理的纯文本，并切成小段

功能：
    1. load_document()   - 根据文件扩展名自动选择解析器
    2. split_documents() - 将长文档切成适合向量化的小块（Chunk）
"""
import os
from typing import List

from langchain_community.document_loaders import PyPDFLoader, Docx2txtLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.schema import Document


def load_document(file_path: str) -> List[Document]:
    """
    根据文件类型自动选择解析器，返回 LangChain Document 列表。

    参数:
        file_path (str): 文件路径，例如 "uploads/resume.pdf"

    返回:
        List[Document]: 每个 Document 包含：
            - page_content: 页面文字内容
            - metadata: 元信息（source、page 等）

    🌰 例子:
        输入:  "uploads/resume.pdf"（一份10页简历）
        输出:  [
                 Document(page_content="张三，5年Python经验...", metadata={"page": 0}),
                 Document(page_content="工作经历：...", metadata={"page": 1}),
                 ...
               ]

    异常:
        FileNotFoundError: 文件不存在
        ValueError: 不支持的文件格式
    """
    # 检查文件是否存在
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"文件不存在：{file_path}")

    # 获取文件扩展名，转小写方便判断
    file_ext = os.path.splitext(file_path)[1].lower()

    try:
        if file_ext == ".pdf":
            # PDF 解析器：逐页读取，每页一个 Document
            loader = PyPDFLoader(file_path)
            print(f"✅ 检测到 PDF 文件：{file_path}")

        elif file_ext in [".docx", ".doc"]:
            # Word 文档解析器：整个文档为一个 Document
            loader = Docx2txtLoader(file_path)
            print(f"✅ 检测到 Word 文件：{file_path}")

        else:
            raise ValueError(
                f"不支持的文件格式：{file_ext}，"
                f"目前仅支持 PDF (.pdf) 和 Word (.docx/.doc)"
            )

        # 执行解析，得到原始文档列表
        raw_documents = loader.load()

        # 过滤掉空页面（有些 PDF 扫描件会有空页）
        raw_documents = [
            doc for doc in raw_documents
            if doc.page_content.strip()
        ]

        print(f"📄 解析完成，共 {len(raw_documents)} 页/段（已过滤空页）")
        return raw_documents

    except (FileNotFoundError, ValueError):
        raise
    except Exception as e:
        raise RuntimeError(f"文件解析失败：{file_path}\n原因：{str(e)}") from e


def split_documents(
    documents: List[Document],
    chunk_size: int = 500,
    chunk_overlap: int = 50
) -> List[Document]:
    """
    把长文档切成小块（Chunk），方便向量化和精准检索。

    为什么要切块？
    🌰 类比：你要在图书馆找「Python异步编程」的内容
         不可能把整本书都塞给AI，而是切成「每500字一段」
         这样检索时只找相关的那几段，又快又准
         过长的文本还会超出 LLM 的 context window 限制

    参数:
        documents   (List[Document]): load_document() 返回的文档列表
        chunk_size  (int): 每块最多字符数，默认 500
                           🌰 大约是一段简历工作经历的长度
        chunk_overlap (int): 相邻块重叠字符数，默认 50
                           🌰 防止一句话被切断，就像书页之间留白

    返回:
        List[Document]: 切好的文档块列表，metadata 中保留原始来源信息

    补充决策：
        separators 顺序：段落 > 换行 > 中文句号/感叹号/问号 > 空格 > 字符
        这样优先保留语义完整的段落，避免在句子中间截断
    """
    if not documents:
        print("⚠️  输入文档列表为空，返回空列表")
        return []

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        # 🌰 切割优先级：先沿章节/段落切，不够小再沿句子切，最后按字符
        separators=["\n\n", "\n", "。", "！", "？", "；", "，", " ", ""]
    )

    chunks = splitter.split_documents(documents)

    print(f"✂️  文档切块完成：{len(documents)} 页/段 → {len(chunks)} 个 Chunk")

    # 打印第一个 chunk 让你看看效果
    if chunks:
        preview = chunks[0].page_content[:100].replace("\n", " ")
        print(f"\n📌 第一个 Chunk 示例（前100字）：\n{preview}...\n")

    return chunks


# ============ 测试区域 ============
if __name__ == "__main__":
    # 🧪 直接运行这个文件来测试解析效果
    # 用法：python backend/document_loader.py path/to/your/file.pdf

    import sys

    if len(sys.argv) < 2:
        print("用法：python backend/document_loader.py <文件路径>")
        print("示例：python backend/document_loader.py test.pdf")
        sys.exit(1)

    test_file = sys.argv[1]

    docs = load_document(test_file)
    chunks = split_documents(docs)

    if chunks:
        avg_len = sum(len(c.page_content) for c in chunks) // len(chunks)
        print(f"\n📊 解析结果汇总：")
        print(f"   原始页数：{len(docs)}")
        print(f"   切块数量：{len(chunks)}")
        print(f"   平均 chunk 长度：{avg_len} 字符")
