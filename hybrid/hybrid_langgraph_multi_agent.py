"""
@FileName: langgraph_qwen_bot.py
@Description: 通过 LangGraph 构建的多智能体客服机器人（数据库 & 知识库），使用 Qwen 或 Ollama 作为基础模型
@Author: HengLine
@Time: 2025/11/6 22:17
"""
import os
import sqlite3
from typing import Annotated, Literal, TypedDict
from dotenv import load_dotenv
########################## langchain
# from langchain_community.vectorstores import Chroma
from langchain_chroma import Chroma
from langchain_community.document_loaders import DirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
# from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_community.chat_models import ChatTongyi
from langchain_community.embeddings import DashScopeEmbeddings
from langchain_community.utilities import SQLDatabase
from langchain_community.agent_toolkits import create_sql_agent
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.messages import HumanMessage, AIMessage
from pydantic import BaseModel, Field
########################## langgraph
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages

# ----------------------------
# 1. 初始化数据库 & 知识库
# ----------------------------
DB_PATH = "../data/customer_service.db"
KNOWLEDGE_DIR = "knowledge_base"
VECTOR_STORE_PATH = "../data/vectorstore"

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
    conn.commit(); conn.close()

def init_rag():
    if os.path.exists(VECTOR_STORE_PATH):
        # return Chroma(persist_directory=VECTOR_STORE_PATH, embedding_function=OllamaEmbeddings(model="qwen:7b"))
        return Chroma(persist_directory=VECTOR_STORE_PATH
                      , embedding_function=DashScopeEmbeddings(model="text-embedding-v1"))
    loader = DirectoryLoader(KNOWLEDGE_DIR, glob="*.txt")
    docs = loader.load()
    splits = RecursiveCharacterTextSplitter(chunk_size=300, chunk_overlap=50).split_documents(docs)
    # vs = Chroma.from_documents(splits, OllamaEmbeddings(model="qwen:7b"), persist_directory=VECTOR_STORE_PATH)
    vs = Chroma.from_documents(splits, DashScopeEmbeddings(model="text-embedding-v1"), persist_directory=VECTOR_STORE_PATH)
    # vs.persist()
    return vs

# ----------------------------
# 2. 定义状态图结构
# ----------------------------
class AgentState(TypedDict):
    messages: Annotated[list, add_messages]
    next: str  # 下一步执行的 agent

# ----------------------------
# 3. 定义各智能体
# ----------------------------
# llm = ChatOllama(base_url="http://localhost:11434", model="qwen3:4b", temperature=0)
llm = ChatTongyi(
    model=os.getenv("MODEL_NAME", "qwen-turbo"),        # 可选: qwen-turbo, qwen-plus, qwen-max, qwen-max-latest
    streaming=True,
    model_kwargs={"temperature": 0},
)

# --- Router Agent ---
class RouteQuery(BaseModel):
    datasource: Literal["order_db", "knowledge_base", "general"] = Field(
        ..., description="问题类型：order_db（订单/用户）、knowledge_base（政策/说明）、general（其他）"
    )

def router_agent(state: AgentState):
    prompt = ChatPromptTemplate.from_messages([
        ("system", "你是一个路由智能体，请判断用户问题属于哪一类：\n"
                   "- order_db：涉及订单、发货、用户信息等\n"
                   "- knowledge_base：涉及退货、产品说明、FAQ等\n"
                   "- general：闲聊、无法分类的问题"),
        ("human", "{input}")
    ])
    router_llm = llm.with_structured_output(RouteQuery)
    response = router_llm.invoke(prompt.format_messages(input=state["messages"][-1].content))
    return {"next": response.datasource}

# --- DB Agent ---
def db_agent(state: AgentState):
    db = SQLDatabase.from_uri(f"sqlite:///{DB_PATH}")
    agent = create_sql_agent(
        llm=llm,
        db=db,
        agent_type="openai-tools",  # LangChain 会自动适配 Ollama 的 function calling
        handle_parsing_errors=True
    )
    last_msg = state["messages"][-1].content
    try:
        result = agent.invoke({"input": last_msg})
        answer = result["output"]
    except Exception as e:
        answer = f"数据库查询失败：{str(e)}"
    return {"messages": [AIMessage(content=answer)]}

# --- RAG Agent ---
def rag_agent(state: AgentState):
    vectorstore = init_rag()
    retriever = vectorstore.as_retriever(k=3)
    query = state["messages"][-1].content
    docs = retriever.invoke(query)
    context = "\n\n".join([d.page_content for d in docs])
    if not context.strip():
        return {"messages": [AIMessage(content="知识库中未找到相关信息。")]}
    prompt = f"你是客服，请根据以下资料回答：\n{context}\n\n问题：{query}\n回答："
    response = llm.invoke(prompt)
    return {"messages": [AIMessage(content=response.content)]}

# --- General Agent ---
def general_agent(state: AgentState):
    prompt = ChatPromptTemplate.from_messages([
        ("system", "你是一个友好客服，但无法访问订单或知识库。请礼貌回应。"),
        ("human", "{input}")
    ])
    response = llm.invoke(prompt.format_messages(input=state["messages"][-1].content))
    return {"messages": [AIMessage(content=response.content)]}

# ----------------------------
# 4. 构建 LangGraph 工作流
# ----------------------------

# 路由逻辑
def route_to_agent(state: AgentState) -> Literal["db_agent", "rag_agent", "general_agent"]:
    return state["next"]

# 构建 LangGraph
graph_builder = StateGraph(AgentState)
graph_builder.add_node("router", router_agent)
graph_builder.add_node("db_agent", db_agent)
graph_builder.add_node("rag_agent", rag_agent)
graph_builder.add_node("general_agent", general_agent)
# 路由到具体 agent
graph_builder.add_conditional_edges(
    "router",
    route_to_agent,
    {"order_db": "db_agent", "knowledge_base": "rag_agent", "general": "general_agent"}
)

graph_builder.add_edge("db_agent", END)
graph_builder.add_edge("rag_agent", END)
graph_builder.add_edge("general_agent", END)
# 设置入口
graph_builder.set_entry_point("router")
app = graph_builder.compile()

# ----------------------------
# 5. 主程序
# ----------------------------
def main():
    init_database()
    print("多智能体客服（LangGraph + Qwen）已启动！")
    print("示例问题：")
    print("  - 查询张三的订单状态？")
    print("  - 最新的退货政策？")
    print("  - 你好！")
    print("输入 'quit' 退出。\n")

    while True:
        user_input = input("用户: ").strip()
        if not user_input:
            continue

        if user_input and user_input.lower() in {"quit", "exit"}:
            break

        try:
            inputs = {"messages": [HumanMessage(content=user_input)]}
            for output in app.stream(inputs):
                for key, value in output.items():
                    if key != "router":  # 跳过 router 的中间状态
                        if "messages" in value:
                            print("智能客服:", value["messages"][-1].content)
        except Exception as e:
            print("智能客服: 系统出错，请稍后再试。", str(e))

if __name__ == "__main__":
    main()