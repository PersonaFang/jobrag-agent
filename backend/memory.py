# backend/memory.py
"""
对话记忆与会话管理模块
🌰 类比：让 Agent 像真实HR一样记住上下文
         你说「刚才那个候选人」，它知道你在说谁
         不用每次都重新介绍背景

说明：
    LangGraph 内置了 MemorySaver 处理 Agent 的消息记忆，
    本模块额外封装「会话管理器」（SessionManager），用于：
    1. 多用户隔离（不同用户不互相干扰）
    2. 对话历史持久化（保存到 JSON 文件，方便导出报告）
    3. 会话元信息管理（记录用了哪个JD和简历）

功能：
    SessionManager - 会话管理器类
    session_manager - 全局单例（整个应用共用）
"""
import json
import os
from datetime import datetime
from typing import Dict, List, Optional


class SessionManager:
    """
    会话管理器：管理多个用户的独立分析会话。

    🌰 类比：就像一家餐厅的「包间管理员」
             不同的客人（用户）在不同的包间（session）里
             互不干扰，各自有独立的对话历史

    使用方式：
        # 创建新会话
        session_id = session_manager.create_session("jd.pdf", "resume.pdf")

        # 记录消息
        session_manager.add_message(session_id, "user", "候选人匹配吗？")
        session_manager.add_message(session_id, "assistant", "匹配度7/10...")

        # 获取历史
        history = session_manager.get_session_history(session_id)

        # 保存到文件
        session_manager.save_session(session_id)
    """

    def __init__(self, sessions_dir: str = "./sessions"):
        """
        初始化会话管理器。

        参数:
            sessions_dir (str): 会话 JSON 文件的保存目录，默认 ./sessions
        """
        self.sessions_dir = sessions_dir
        os.makedirs(sessions_dir, exist_ok=True)

        # 内存中的活跃会话字典
        # 🌰 类比：接待台上的「正在进行中的包间登记本」
        self.active_sessions: Dict[str, dict] = {}

    def create_session(self, jd_filename: str, resume_filename: str) -> str:
        """
        创建新的分析会话，返回唯一的 session_id。

        参数:
            jd_filename     (str): JD 文件名（仅用于记录，不影响功能）
            resume_filename (str): 简历文件名

        返回:
            str: 唯一的会话ID，格式为 session_YYYYMMDD_HHMMSS

        🌰 每次上传新的JD+简历组合，就创建一个新会话
           就像餐厅每次有新客人，就开一个新包间

        补充决策：
            用时间戳生成 ID，简单且可读，足够唯一（不考虑毫秒级并发场景）
        """
        # 用时间戳生成唯一 ID（格式：session_20240528_143052）
        session_id = f"session_{datetime.now().strftime('%Y%m%d_%H%M%S')}"

        self.active_sessions[session_id] = {
            "session_id": session_id,
            "jd_filename": jd_filename,
            "resume_filename": resume_filename,
            "created_at": datetime.now().isoformat(),
            "updated_at": datetime.now().isoformat(),
            "messages": []
        }

        print(f"✅ 新会话已创建：{session_id}")
        print(f"   JD: {jd_filename} | 简历: {resume_filename}")
        return session_id

    def add_message(self, session_id: str, role: str, content: str) -> None:
        """
        向指定会话追加一条对话消息。

        参数:
            session_id (str): 目标会话ID
            role       (str): 消息角色，"user"（用户）或 "assistant"（Agent）
            content    (str): 消息内容文本

        异常:
            ValueError: 会话ID不存在
        """
        if session_id not in self.active_sessions:
            raise ValueError(
                f"会话 {session_id} 不存在，请先调用 create_session()"
            )

        if role not in ("user", "assistant"):
            raise ValueError(f"role 必须是 'user' 或 'assistant'，当前值：{role}")

        self.active_sessions[session_id]["messages"].append({
            "role": role,
            "content": content,
            "timestamp": datetime.now().isoformat()
        })

        # 更新最后活跃时间
        self.active_sessions[session_id]["updated_at"] = datetime.now().isoformat()

    def get_session_history(self, session_id: str) -> List[dict]:
        """
        获取指定会话的完整对话历史。

        参数:
            session_id (str): 会话ID

        返回:
            List[dict]: 消息列表，每条消息包含 role、content、timestamp
                        如果会话不存在，返回空列表
        """
        if session_id not in self.active_sessions:
            return []
        return self.active_sessions[session_id]["messages"]

    def get_session_info(self, session_id: str) -> Optional[dict]:
        """
        获取会话元信息（文件名、创建时间等）。

        参数:
            session_id (str): 会话ID

        返回:
            dict 或 None: 会话信息字典，不存在则返回 None
        """
        return self.active_sessions.get(session_id)

    def save_session(self, session_id: str) -> str:
        """
        将会话数据持久化到本地 JSON 文件。

        参数:
            session_id (str): 要保存的会话ID

        返回:
            str: 保存的文件路径

        🌰 类比：把包间的服务记录归档到「客户档案柜」
                 方便以后查阅或导出分析报告
        """
        if session_id not in self.active_sessions:
            print(f"⚠️  会话 {session_id} 不存在，跳过保存")
            return ""

        file_path = os.path.join(self.sessions_dir, f"{session_id}.json")

        try:
            with open(file_path, "w", encoding="utf-8") as f:
                json.dump(
                    self.active_sessions[session_id],
                    f,
                    ensure_ascii=False,  # 保留中文字符，不转义为 \uXXXX
                    indent=2             # 格式化输出，方便人工查阅
                )
            print(f"💾 会话已保存：{file_path}")
            return file_path

        except OSError as e:
            print(f"❌ 会话保存失败：{str(e)}")
            return ""

    def load_session(self, session_id: str) -> bool:
        """
        从文件加载历史会话（恢复之前保存的会话）。

        参数:
            session_id (str): 要加载的会话ID

        返回:
            bool: 加载成功返回 True，文件不存在返回 False

        🌰 类比：从档案柜取出客户历史记录，继续上次未完成的分析
        """
        file_path = os.path.join(self.sessions_dir, f"{session_id}.json")

        if not os.path.exists(file_path):
            print(f"⚠️  未找到会话文件：{file_path}")
            return False

        try:
            with open(file_path, "r", encoding="utf-8") as f:
                session_data = json.load(f)

            self.active_sessions[session_id] = session_data
            print(f"📂 会话已加载：{session_id}")
            return True

        except (json.JSONDecodeError, OSError) as e:
            print(f"❌ 会话加载失败：{str(e)}")
            return False

    def delete_session(self, session_id: str) -> None:
        """
        删除内存中的会话（不删除已保存的文件）。

        参数:
            session_id (str): 要删除的会话ID
        """
        if session_id in self.active_sessions:
            del self.active_sessions[session_id]
            print(f"🗑️  会话已删除：{session_id}")

    def list_sessions(self) -> List[str]:
        """
        列出所有内存中的活跃会话ID。

        返回:
            List[str]: 会话ID列表
        """
        return list(self.active_sessions.keys())

    def get_message_count(self, session_id: str) -> int:
        """
        获取指定会话的消息数量（用于统计显示）。

        参数:
            session_id (str): 会话ID

        返回:
            int: 消息条数，会话不存在则返回 0
        """
        history = self.get_session_history(session_id)
        return len(history)


# ============================================================
# 全局单例：整个应用共用一个会话管理器
# 🌰 类比：整个餐厅只有一个「包间管理员」，统一管理所有包间
# ============================================================
session_manager = SessionManager()
