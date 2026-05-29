# backend/agent.py
"""
LangGraph ReAct Agent 核心模块
这是整个项目最重要的文件！

ReAct = Reasoning + Acting（推理 + 行动）
🌰 类比：像一个「有逻辑的HR助理」：
    1. 思考(Reason)：我需要了解候选人的技术栈
    2. 行动(Act)：调用「简历检索」工具查找
    3. 观察(Observe)：找到了"5年Python经验"
    4. 思考：还需要对比JD要求
    5. 行动：调用「JD检索」工具
    6. 观察：JD要求3年以上Python
    7. 输出结论：候选人满足要求，匹配度高

功能：
    1. create_jd_tool()      - 创建 JD 检索工具
    2. create_resume_tool()  - 创建简历检索工具
    3. create_agent()        - 组装完整的 ReAct Agent
    4. run_analysis()        - 运行 Agent 分析并返回结果
"""
import os
from typing import Optional

from dotenv import load_dotenv
from langchain_community.chat_models import ChatTongyi
from langchain.tools.retriever import create_retriever_tool
from langgraph.prebuilt import create_react_agent
from langgraph.checkpoint.memory import MemorySaver

# 加载本地 .env 文件中的环境变量
load_dotenv()


# ============================================================
# Agent 系统提示词（工作手册）
# 🌰 类比：告诉HR助理他的职责、工具和输出格式要求
# ============================================================
SYSTEM_PROMPT = """你是一个专业的HR招聘分析助理，负责分析职位描述（JD）和候选人简历的匹配度。

你有两个工具可以使用：
1. search_job_description: 从JD中搜索岗位要求
2. search_resume: 从简历中搜索候选人信息

## 分析流程（请严格按此顺序）：
1. 首先调用 search_job_description 搜索岗位核心要求（技能、经验年限、学历）
2. 再调用 search_resume 搜索候选人的对应情况
3. 如有不清楚的地方，可再次调用工具深挖细节
4. 对比分析，给出结构化报告

## 输出格式（请严格按照以下格式输出，不要省略任何部分）：
---
### 📊 匹配度评分：X/10

### ✅ 匹配项（候选人具备的要求）
- [列举匹配点，附具体数据，如：Python 5年 ✓ JD要求3年]

### ❌ 差距项（候选人不足的地方）
- [列举不匹配点，说明差距程度]

### 💡 综合建议
[2-3句总结，明确给出「推荐面试 / 谨慎考虑 / 不推荐」的结论]
---

## 重要原则：
- 请用中文回答
- 分析要有理有据，必须引用简历和JD的原文内容
- 评分要有逻辑依据，不要主观臆断
- 如果信息不足，说明哪些内容在文档中未找到"""


def create_jd_tool(jd_retriever):
    """
    创建「JD检索」工具，供 Agent 调用以从职位描述中查找信息。

    参数:
        jd_retriever: 已配置好的 JD 检索器（基础/混合/多角度均可）

    返回:
        Tool: LangChain Tool 对象，Agent 可通过名称 search_job_description 调用

    🌰 类比：给HR助理一本「JD手册」，他可以随时翻阅查找岗位要求
    """
    jd_tool = create_retriever_tool(
        retriever=jd_retriever,
        name="search_job_description",           # Agent 通过此名称调用工具
        description="""搜索职位描述（JD）中的信息。
当你需要了解以下内容时使用此工具：
- 岗位要求的技能和编程语言
- 工作经验年限要求
- 学历和专业要求
- 工作职责和业务背景
- 薪资范围和福利（如有）
- 公司对候选人的期望和加分项
示例：search_job_description("Python后端工程师技术要求")"""
    )
    return jd_tool


def create_resume_tool(resume_retriever):
    """
    创建「简历检索」工具，供 Agent 调用以从候选人简历中查找信息。

    参数:
        resume_retriever: 已配置好的简历检索器

    返回:
        Tool: LangChain Tool 对象，Agent 可通过名称 search_resume 调用

    🌰 类比：给HR助理候选人的「简历档案」，他可以查询任何简历信息
    """
    resume_tool = create_retriever_tool(
        retriever=resume_retriever,
        name="search_resume",
        description="""搜索候选人简历中的信息。
当你需要了解以下内容时使用此工具：
- 候选人的工作经历和公司背景
- 技术技能、编程语言和框架
- 教育背景和专业
- 项目经验和成果
- 证书、荣誉和成就
- 工作年限和职位级别
示例：search_resume("Python开发经验和项目经历")"""
    )
    return resume_tool


def create_agent(jd_retriever, resume_retriever):
    """
    创建完整的 JobRAG ReAct Agent。

    🌰 整体类比：
        这个 Agent 就像一个「智能HR分析师」：
        - 大脑：qwen-plus LLM（负责推理和判断）
        - 双手：JD检索工具 + 简历检索工具
        - 记忆：MemorySaver（多轮对话不丢上下文）
        - 工作手册：SYSTEM_PROMPT（规定分析流程和输出格式）

    参数:
        jd_retriever    : JD 文档检索器
        resume_retriever: 简历文档检索器

    返回:
        CompiledGraph: LangGraph 编译好的 Agent 状态机

    技术决策：
        使用 create_react_agent（LangGraph 官方 prebuilt）而非手动构建 Graph，
        原因：prebuilt 已处理好工具调用循环、错误重试等边界情况，
        更稳定，且代码量少，面试中更易解释清楚。
    """
    # 1. 初始化 LLM（Agent的「大脑」）
    # 通义千问模型选择：
    #   qwen-turbo  - 速度最快，成本最低，适合简单分析
    #   qwen-plus   - 平衡性价比，推理能力强，推荐 ✅
    #   qwen-max    - 效果最好，成本最高，适合高质量要求场景
    llm = ChatTongyi(
        model="qwen-plus",   # 平衡性价比：推理能力强、速度快
        temperature=0,        # 0=确定性输出，不要「创意」，要准确分析
        streaming=True        # 开启流式输出，前端实时显示分析过程
    )

    # 2. 准备工具列表（Agent的「双手」）
    tools = [
        create_jd_tool(jd_retriever),        # 工具1：查JD
        create_resume_tool(resume_retriever)  # 工具2：查简历
    ]

    # 3. 创建 Memory（对话记忆）
    # 🌰 类比：让HR助理记住整个对话上下文，
    #          你说「刚才的那个问题」他还知道你在问什么
    memory = MemorySaver()

    # 4. 使用 LangGraph prebuilt 创建 ReAct Agent
    # state_modifier 即 system prompt，LangGraph 0.4.x 的标准写法
    agent = create_react_agent(
        model=llm,
        tools=tools,
        checkpointer=memory,       # 注入记忆模块，支持多轮对话
        state_modifier=SYSTEM_PROMPT  # 注入系统提示，规定行为准则
    )

    print("✅ LangGraph ReAct Agent 创建完成")
    print(f"   工具数量：{len(tools)} 个（search_job_description, search_resume）")
    print(f"   使用模型：qwen-plus（temperature=0）")
    print(f"   记忆模式：MemorySaver（多轮对话）")

    return agent


def run_analysis(
    agent,
    query: str,
    session_id: str = "default"
) -> str:
    """
    运行 Agent 分析，返回最终回复文本。

    参数:
        agent     : create_agent() 返回的 Agent 实例
        query (str): 用户的问题/指令
        session_id (str): 会话ID，相同ID的对话共享记忆
                          🌰 就像每个HR对话都有自己的「工作台编号」

    返回:
        str: Agent 的最终回复文本

    🌰 使用示例：
        query = "请分析这份简历和JD的匹配度，重点看技术栈"
        → Agent 自动：
          1. 调用 search_job_description("技术栈要求")
          2. 调用 search_resume("技术技能")
          3. 对比分析
          4. 输出结构化报告

    异常:
        RuntimeError: Agent 运行出错
    """
    # config: 指定会话ID，实现同一会话内的多轮记忆
    config = {"configurable": {"thread_id": session_id}}

    # 构建输入消息格式（LangGraph 标准格式）
    input_messages = {"messages": [("human", query)]}

    print(f"\n🤖 Agent 开始分析...")
    print(f"   问题：{query[:50]}{'...' if len(query) > 50 else ''}")
    print(f"   会话ID：{session_id}\n")

    full_response = ""

    try:
        # 流式输出（实时获取 Agent 的思考和工具调用过程）
        for chunk in agent.stream(
            input_messages,
            config=config,
            stream_mode="values"
        ):
            messages = chunk.get("messages", [])
            if messages:
                last_message = messages[-1]
                # 只取 AI 的最终回复（跳过中间的工具调用消息）
                if hasattr(last_message, 'content') and last_message.type == "ai":
                    # 确保是字符串内容（非空的 tool_call）
                    content = last_message.content
                    if isinstance(content, str) and content.strip():
                        full_response = content

        if not full_response:
            full_response = "Agent 未返回有效回复，请重试或检查 API Key 配置。"

        return full_response

    except Exception as e:
        error_msg = f"Agent 分析出错：{str(e)}"
        print(f"❌ {error_msg}")
        raise RuntimeError(error_msg) from e


# ============ 直接运行测试 ============
if __name__ == "__main__":
    # 🧪 运行此文件进行快速功能验证（需要有效的 API Key）
    # python backend/agent.py
    print("⚠️  请使用 tests/test_pipeline.py 进行完整测试")
    print("运行命令：python tests/test_pipeline.py")
