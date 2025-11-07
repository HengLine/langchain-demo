"""
@FileName: langgraph_qwen_bot.py
@Description: 通过 LangGraph 构建的多智能体客服机器人（数据库 & 知识库，自动摘要记忆，支持多轮对话，上下文理解），使用 Qwen 或 Ollama 作为基础模型
@Author: HengLine
@Time: 2025/11/6 22:17
"""
import os
import sqlite3
from typing import Annotated, Literal, TypedDict

from dotenv import load_dotenv
########################## langchain
from langchain_chroma import Chroma
from langchain_community.agent_toolkits import create_sql_agent
from langchain_community.chat_models import ChatTongyi
from langchain_community.document_loaders import DirectoryLoader
from langchain_community.embeddings import DashScopeEmbeddings
from langchain_community.utilities import SQLDatabase
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser
from langchain_text_splitters import RecursiveCharacterTextSplitter
########################## langgraph
from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages
from pydantic import BaseModel, Field

# ----------------------------
# 1. 初始化数据库 & 知识库
# ----------------------------
DB_PATH = "../data/customer_service.db"
KNOWLEDGE_DIR = "knowledge_base"
VECTOR_STORE_PATH = "../data/vectorstore"
#
THRESHOLD = 6  # 每6轮触发摘要
KEEP_RECENT = 4  # 摘要后保留最近4轮

# 加载 .env 文件中的环境变量
load_dotenv()


def init_database():
    if os.path.exists(DB_PATH):
        return
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute('CREATE TABLE users (id INTEGER PRIMARY KEY, name TEXT)')
    cur.execute('''CREATE TABLE orders (
        id INTEGER PRIMARY KEY, user_id INTEGER, product TEXT, status TEXT,
        FOREIGN KEY(user_id) REFERENCES users(id))''')
    cur.executemany("INSERT INTO users VALUES (?, ?)", [(1, "张三"), (2, "李四")])
    cur.executemany("INSERT INTO orders VALUES (?, ?, ?, ?)", [
        (1, 1, "无线耳机", "delivered"),
        (2, 1, "键盘", "shipped"),
        (3, 2, "支架", "pending")
    ])
    conn.commit()
    conn.close()


def init_rag():
    if os.path.exists(VECTOR_STORE_PATH):
        return Chroma(persist_directory=VECTOR_STORE_PATH
                      , embedding_function=DashScopeEmbeddings(model="text-embedding-v1"))
    loader = DirectoryLoader(KNOWLEDGE_DIR, glob="*.txt")
    docs = loader.load()
    splits = RecursiveCharacterTextSplitter(chunk_size=300, chunk_overlap=50).split_documents(docs)
    vs = Chroma.from_documents(splits, DashScopeEmbeddings(model="text-embedding-v1"), persist_directory=VECTOR_STORE_PATH)
    return vs


# ----------------------------
# 2. 定义状态图结构
# ----------------------------
class AgentState(TypedDict):
    messages: Annotated[list, add_messages]
    summary: str  # 对话自动摘要（可选）
    next: str  # 下一步执行的 agent


# ----------------------------
# 3. 定义各智能体
# ----------------------------
llm = ChatTongyi(
    model=os.getenv("MODEL_NAME", "qwen-turbo"),  # 可选: qwen-turbo, qwen-plus, qwen-max, qwen-max-latest
    streaming=True,
    model_kwargs={"temperature": 0},
)


# --- 路由 Agent ---
class RouteQuery(BaseModel):
    datasource: Literal["order_db", "knowledge_base", "general"] = Field(
        ..., description="问题类型：order_db（订单/用户）、knowledge_base（政策/说明）、general（其他）"
    )


def router_agent(state: AgentState):
    messages = state["messages"]
    summary = state.get("summary", "").strip()

    # 构建带上下文的输入
    input_msgs = []
    if summary:
        input_msgs.append(SystemMessage(content=f"对话背景：{summary}"))
    input_msgs.extend(messages)

    prompt = [
        SystemMessage(content="你是一个路由智能体，请严格按以下规则输出一个词：\n"
                              "- 如果问题涉及订单、用户、发货、商品状态 → 输出：order_db\n"
                              "- 如果问题涉及退货、换货、政策、说明书、FAQ → 输出：knowledge_base\n"
                              "- 其他问题（如闲聊、问候、无法判断） → 输出：general\n"
                              "只输出一个词，不要任何解释、标点或多余内容。"),
        *input_msgs
    ]
    # router_llm = llm.with_structured_output(RouteQuery)
    # response = router_llm.invoke(prompt)
    # return {"next": response.datasource}

    response = llm.invoke(prompt)
    route_str = response.content.strip()

    # 安全归一化
    if "order_db" in route_str:
        route = "order_db"
    elif "knowledge_base" in route_str:
        route = "knowledge_base"
    else:
        route = "general"

    print(f"[路由调试] 原始输出: '{response.content}' → 归一化: {route}")
    return {"next": route}


# --- DB Agent ---
def db_agent(state: AgentState):
    # 1. 从对话历史中提取用户身份
    user_name = None
    for msg in state["messages"]:
        if isinstance(msg, HumanMessage):
            content = msg.content
            if "我是" in content or "我叫" in content or "我的名字是" in content:
                # 简单提取姓名（可扩展为 NER）
                for keyword in ["我是", "我叫", "我的名字是"]:
                    if keyword in content:
                        name = content.split(keyword)[-1].strip("。！？,. ")
                        if name:
                            user_name = name
                            break
            if user_name:
                break

    # 2. 改写用户查询，显式包含用户名
    original_query = state["messages"][-1].content
    enhanced_query = f"（当前用户姓名：{user_name}）{original_query}" if user_name else original_query
    print(f"[DB 调试] 增强后查询: {enhanced_query}")

    # 自定义 prompt，指导 Agent 如何查用户
    prompt = ChatPromptTemplate.from_messages([
        ("system", "你是一个订单查询助手。数据库包含 users(id, name) 和 orders(user_id, product, status) 表。\n"
                   "当用户提到姓名（如'张三'），请先从 users 表查 id，再关联 orders 表。\n"
                   "只用简洁明确的中文返回最终答案，不要输出 SQL 信息。"),
        ("human", "{input}"),
        MessagesPlaceholder("agent_scratchpad")
    ])

    # 3. 调用 SQL Agent
    db = SQLDatabase.from_uri(f"sqlite:///{DB_PATH}")
    agent_executor = create_sql_agent(
        llm=llm,
        db=db,
        extra_prompt_messages=prompt.messages,
        agent_type="openai-tools",  # LangChain 会自动适配 Ollama 的 function calling
        handle_parsing_errors=True,
        verbose=False
    )
    try:
        result = agent_executor.invoke({"input": enhanced_query})
        answer = result["output"]
    except Exception as e:
        answer = f"数据库查询失败：{str(e)}"
    return {"messages": [AIMessage(content=answer)]}


# --- RAG Agent ---
def rag_agent(state: AgentState):
    # 1. 获取原始问题
    original_query = state["messages"][-1].content

    # 2. 结合摘要和最近消息，重写查询
    summary = state.get("summary", "")
    recent_msgs = state["messages"][-3:]  # 最近2-3条

    # 构建上下文字符串
    context_parts = []
    if summary:
        context_parts.append(f"背景摘要：{summary}")
    for msg in recent_msgs[:-1]:  # 不包含当前问题
        role = "用户" if isinstance(msg, HumanMessage) else "客服"
        context_parts.append(f"{role}: {msg.content}")

    context_str = "\n".join(context_parts)

    # 3. 让 LLM 重写查询（消除指代）
    if context_str.strip():
        rewrite_prompt = [
            SystemMessage(content="你是一个查询重写助手。请结合对话上下文，将用户的当前问题改写为一个独立、明确、无指代的完整问题。"),
            HumanMessage(content=f"上下文：\n{context_str}\n\n当前问题：{original_query}\n\n改写后的问题：")
        ]
        rewritten = llm.invoke(rewrite_prompt)
        enhanced_query = rewritten.content.strip()
    else:
        enhanced_query = original_query

    print(f"[RAG 调试] 原始查询: '{original_query}' → 增强查询: '{enhanced_query}'")

    # 4. 用增强查询执行 RAG
    retriever = init_rag().as_retriever(k=3)
    docs = retriever.invoke(enhanced_query)
    context = "\n\n".join([d.page_content for d in docs]) or "知识库中未找到相关信息。"

    answer_prompt = ChatPromptTemplate.from_messages([
        ("system", "你是客服，请根据以下资料简洁回答问题，不要反问。"),
        ("human", f"资料：{context}\n\n问题：{enhanced_query}")
    ])
    rag_chain = answer_prompt | llm | StrOutputParser()

    result = rag_chain.invoke({"context": context, "query": enhanced_query})
    return {"messages": [AIMessage(content=result)]}


# 其他 Agent
def general_agent(state: AgentState):
    messages = state["messages"]
    summary = state.get("summary", "").strip()
    input_msgs = []
    if summary:
        input_msgs.append(SystemMessage(content=f"背景：{summary}"))
    input_msgs.extend(messages)

    prompt = [
        SystemMessage(content="你是一个友好客服，但无法访问订单或知识库。"),
        *input_msgs
    ]
    response = llm.invoke(prompt)

    return {"messages": [AIMessage(content=response.content)]}


# ----------------------------
# 摘要节点
# ----------------------------
def summarizer_node(state: AgentState):
    messages = state["messages"]
    current_summary = state.get("summary", "")
    if len(messages) < THRESHOLD:
        return {"summary": current_summary}

    # 构建摘要内容
    history = []
    if current_summary:
        history.append(f"之前的摘要：{current_summary}")
    for msg in messages:
        role = "用户" if isinstance(msg, HumanMessage) else "客服"
        history.append(f"{role}: {msg.content}")

    summary_prompt = (
            "请将以下对话压缩成一段简洁中文摘要（100字内），"
            "保留关键信息（如姓名、订单、产品、状态、已确认事项）：\n\n" +
            "\n".join(history)
    )
    summary_resp = llm.invoke(summary_prompt)
    new_summary = summary_resp.content.strip()

    # 裁剪消息
    kept_messages = messages[-KEEP_RECENT:]
    return {"summary": new_summary, "messages": kept_messages}


# ----------------------------
# 4. 构建 LangGraph 工作流
# ----------------------------
# 路由逻辑
def route_to_agent(state: AgentState) -> Literal["db_agent", "rag_agent", "general_agent"]:
    return state["next"]


def should_summarize(state: AgentState) -> Literal["summarizer", "stop"]:
    return "summarizer" if len(state["messages"]) >= THRESHOLD else "stop"


# ----------------------------
# 构建 LangGraph
# ----------------------------
graph_builder = StateGraph(AgentState)
graph_builder.add_node("router", router_agent)
graph_builder.add_node("db_agent", db_agent)
graph_builder.add_node("rag_agent", rag_agent)
graph_builder.add_node("general_agent", general_agent)
graph_builder.add_node("summarizer", summarizer_node)

# 设置入口
graph_builder.set_entry_point("router")

# 路由到具体 agent
graph_builder.add_conditional_edges(
    "router",
    route_to_agent,
    {"order_db": "db_agent", "knowledge_base": "rag_agent", "general": "general_agent"}
)

# 每个 agent 后检查是否需要摘要
for agent in ["db_agent", "rag_agent", "general_agent"]:
    graph_builder.add_conditional_edges(
        agent,
        should_summarize,
        {"summarizer": "summarizer", "stop": END}
    )

# 摘要后回到 router（继续下一轮）
# graph_builder.add_edge("summarizer", "router")
graph_builder.add_edge("summarizer", END)

graph_builder.add_edge("db_agent", END)
graph_builder.add_edge("rag_agent", END)
graph_builder.add_edge("general_agent", END)

app = graph_builder.compile()


# ----------------------------
# 5. 主程序
# ----------------------------
def main():
    init_database()
    print("多智能体客服（LangGraph + Qwen）已启动！")
    print(f"支持长对话，超过{THRESHOLD}轮自动压缩上下文。")
    print("示例问题：")
    print("  - 查询张三的订单状态？")
    print("  - 最新的退货政策？")
    print("  - 你好！")
    print("输入 'quit' 退出。\n")

    # 初始状态
    state = {"messages": [], "summary": "", "next": ""}

    while True:
        user_input = input("用户: ").strip()
        if not user_input:
            continue

        if user_input and user_input.lower() in {"quit", "exit"}:
            break

        try:
            # 添加用户消息
            state["messages"].append(HumanMessage(content=user_input))

            try:
                state = app.invoke(state)  # LangGraph 自动追加 AI 消息
            except Exception as e:
                print(f"系统错误: {e}")
                continue

                # 打印 AI 回复
            if state["messages"] and isinstance(state["messages"][-1], AIMessage):
                print("智能客服:", state["messages"][-1].content)

                # 调试信息
            print(f"[DEBUG] 对话轮数: {len(state['messages'])}, 摘要: {state['summary'][:50]}...")
        except Exception as e:
            print("智能客服: 系统出错，请稍后再试。", str(e))


if __name__ == "__main__":
    main()
