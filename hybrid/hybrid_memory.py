"""
@FileName: hybrid_memory.py
@Description: 用于记录和管理混合客服机器人的对话记忆模块，存储结构化数据，存储关键字段
@Author: HengLine
@Time: 2025/11/8 11:17
"""
# 对话记忆
from langchain.memory import ConversationSummaryMemory
from langchain_core.messages import HumanMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.prompts import PromptTemplate
from langchain_core.messages.base import BaseMessage

class StructuredMemory:
    def __init__(self, llm):
        self.recent_n = 4   # 最近 N 条对话用于摘要
        self.max_memory = 20   # 最大记忆条数
        self.llm = llm
        self.summary_memory = None
        self.user_name = None  # 手动跟踪
        self.init_memory_summary()

    def init_memory_summary(self):
        # 创建自动摘要记忆
        summary_prompt = PromptTemplate.from_template(
            "请将以下对话压缩成一段简洁的中文摘要，保留关键信息（如用户姓名、订单、问题类型）：\n\n{summary}\n\n当前对话：\nHuman: {new_lines}\nAI:"
        )

        self.summary_memory = ConversationSummaryMemory(
            llm=self.llm,
            memory_key="chat_history",
            return_messages=False,  # 如果是 True 以消息对象形式返回，兼容 Agent。 如果 False 则返回纯文本摘要
            human_prefix="Human",
            ai_prefix="AI",
            prompt=summary_prompt  # ← 自定义摘要 prompt
        )


    def save_context(self, user_input: str, ai_output: str):
        # 自动提取姓名
        if "我叫" in user_input or "我是" in user_input or "我的姓名是" in user_input:
            for kw in ["我叫", "我是", "我的姓名是"]:
                if kw in user_input:
                    name = user_input.split(kw)[-1].strip("。！？,. ")
                    if name:
                        self.user_name = name
                        break
        self.summary_memory.save_context({"input": user_input}, {"output": ai_output})

    def extract_user_name_from_messages(self, recent_n=6):
        """
        从消息列表中提取用户最近声明的姓名
        :param recent_n: 只检查最近 N 条消息
        :return: str or None
        """
        recent = self.get_summary_recent(recent_n)  # 最近 N 条，顺序不变（旧→新）
        for msg in reversed(recent):
            if isinstance(msg, HumanMessage):
                text = msg.content
                for trigger in ["我叫", "我是", "我的姓名是"]:
                    if trigger in text:
                        name = text.split(trigger, 1)[-1].strip("。！？,.， ")
                        if name:
                            return name
        return None

    def extract_last_user_name(self) -> str:
        recent_messages = self.get_summary_recent()  # 最近 N 条，顺序不变（旧→新）
        prompt = ChatPromptTemplate.from_messages([
            ("system", "你是一个信息提取助手。请仔细阅读以下对话历史，"
                       "并提取用户在**最近一次发言**中提到的关键信息。"
                       "只返回所需内容，不要解释。"),
            ("human", "对话历史：{history}\n\n"
                      "问题：用户最近提到的姓名是什么？如果没有，返回“未知”。\n"
                      "姓名：")
        ])

        chain = prompt | self.llm | StrOutputParser()
        return chain.invoke({"history": recent_messages})

    def get_latest_user_intent(self, messages, intent_type="name"):
        """
        从最近消息中提取用户最新意图
        intent_type: "name", "product", "order_status", etc.
        """
        recent = messages[-6:]  # 最近6轮
        history = "\n".join(
            f"{'用户' if m.type == 'human' else '客服'}: {m.content}"
            for m in recent
        )

        prompts = {
            "name": "用户最近一次提到的姓名是什么？如果没有，返回“未知”。",
            "product": "用户最近一次提到的产品名称是什么？如果没有，返回“未知”。"
        }

        prompt = ChatPromptTemplate.from_messages([
            ("system", "你是一个精准的信息提取器。只根据对话内容回答，不推测。"),
            ("human", f"对话：\n{history}\n\n{prompts.get(intent_type, '问题')}答案：")
        ])

        return (prompt | self.llm | StrOutputParser()).invoke({})

    def resolve_context_reference(self, current_question: str) -> str:
        """
        根据当前问题，从最近对话中提取最相关的上下文实体。
        返回一个可直接用于 DB/RAG 查询的增强字符串。
        """
        # 1. 将消息转为文本
        history = self.get_summary_recent(6)  # 最近6轮

        # 2. 让 LLM 动态判断需要什么 + 提取
        prompt = ChatPromptTemplate.from_messages([
            ("system", """
                你是一个对话理解助手。请完成两个任务：
            
                任务1：分析用户当前问题，判断需要从上下文中提取关键信息，以匹配用户需求。
                可能类型包括：用户姓名、产品名称、订单状态、订单日期、物流单号等。
                如当前问题没有指定具体的人或产品，你需要在历史对话中寻找相关信息。
                示例：历史对话中有用户提到“我叫张三”，则当用户问“我的订单状态是什么？”时，你需要提取“张三”。
            
                任务2：从对话历史中提取该信息。如果没有，返回“未知”。
            
                只输出提取到的具体值，不要解释、不要输出类型。
            """.strip()),
            ("human", f"当前问题：{current_question}\n\n对话历史：\n{history}\n\n提取结果：")
        ])

        chain = prompt | self.llm | StrOutputParser()
        return chain.invoke({})

    @staticmethod
    def messages_to_text(messages):
        lines = []
        for msg in messages:
            role = "用户" if msg.type == "human" else "客服"
            lines.append(f"{role}: {msg.content}")
        return "\n".join(lines)

    def get_summary_recent(self, recent_n=6):
        """获取最近 N 条对话消息"""
        recent = recent_n if 0 < recent_n <= self.max_memory else -self.recent_n
        messages =  self.get_summary()
        if isinstance(messages, BaseMessage) :
            # 将消息转为文本
            history = "\n".join(
                f"{'用户' if m.type == 'human' else '客服'}: {m.content}"
                for m in messages
            )
            return history[-recent:] if len(history) > recent else history   # 最近 N 条，当 return_messages=True 时，存储的消息为 List[BaseMessage] 列表，才需要切片。否则就是字符串

        return messages

    def clear_memory(self):
        self.summary_memory.clear()

    def get_summary(self):
        """获取摘要记忆的对话历史"""
        return self.summary_memory.load_memory_variables({})["chat_history"]

    def get_user_name(self):
        return self.user_name