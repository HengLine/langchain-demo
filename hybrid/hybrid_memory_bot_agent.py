"""
@FileName: hybrid_bot.py.py
@Description: 基于结构化数据库和 RAG 知识库的混合客服机器人（带自动摘要记忆，支持多轮对话）
@Author: HengLine
@Time: 2025/11/6 15:38
"""
import os
import sqlite3
import traceback
from dotenv import load_dotenv
#
from langchain.agents import create_openai_tools_agent, AgentExecutor
from langchain_community.agent_toolkits import create_sql_agent
from langchain_community.document_loaders import DirectoryLoader
from langchain_community.utilities import SQLDatabase
from langchain_community.chat_models import ChatTongyi
from langchain_community.embeddings import DashScopeEmbeddings
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.tools import Tool
from langchain_chroma import Chroma
# from langchain_ollama import OllamaEmbeddings, ChatOllama

from langchain_text_splitters import RecursiveCharacterTextSplitter

# ----------------------------
# 记忆模块
# ----------------------------
from hybrid.hybrid_memory import StructuredMemory

# 加载 .env 文件中的环境变量
load_dotenv()

# ----------------------------
# 1. 初始化数据库
# ----------------------------
DB_PATH = "../data/customer_service.db"


def init_database():
    if os.path.exists(DB_PATH):
        return
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute('''
        CREATE TABLE users (id INTEGER PRIMARY KEY, name TEXT, email TEXT)
    ''')
    cursor.execute('''
        CREATE TABLE orders (
            id INTEGER PRIMARY KEY,
            user_id INTEGER,
            product TEXT,
            status TEXT,
            order_date TEXT,
            FOREIGN KEY(user_id) REFERENCES users(id)
        )
    ''')
    cursor.executemany("INSERT INTO users VALUES (?, ?, ?)", [
        (1, "张三", "zhangsan@example.com"),
        (2, "李四", "lisi@example.com"),
    ])
    cursor.executemany("INSERT INTO orders VALUES (?, ?, ?, ?, ?)", [
        (1, 1, "无线蓝牙耳机", "delivered", "2024-10-01"),
        (2, 2, "机械键盘", "shipped", "2025-11-01"),
        (3, 1, "智能手机", "shipped", "2025-09-01"),
        (4, 2, "显示器支架", "pending", "2025-11-05"),
    ])
    conn.commit()
    conn.close()


# ----------------------------
# 2. 初始化 RAG 知识库
# ----------------------------
KNOWLEDGE_DIR = "./knowledge_base"
VECTOR_STORE_PATH = "../data/vectorstore"

def init_rag():
    # embedding = OllamaEmbeddings(base_url="http://localhost:11434", model="nomic-embed-text")
    embedding = DashScopeEmbeddings(model="text-embedding-v1")

    if os.path.exists(VECTOR_STORE_PATH):
        vectorstore = Chroma(
            persist_directory=VECTOR_STORE_PATH,
            embedding_function=embedding
        )
        return vectorstore.as_retriever(search_kwargs={"k": 3})

    loader = DirectoryLoader(KNOWLEDGE_DIR, glob="*.txt")
    docs = loader.load()
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=300, chunk_overlap=50)
    splits = text_splitter.split_documents(docs)

    vectorstore = Chroma.from_documents(
        documents=splits,
        embedding=embedding,
        persist_directory=VECTOR_STORE_PATH
    )
    return vectorstore.as_retriever(search_kwargs={"k": 3})



# 定义 LLM
# llm = ChatOllama(base_url="http://localhost:11434", model="qwen3:4b", temperature=0)
llm = ChatTongyi(model=os.getenv("MODEL_NAME", "qwen-turbo"), model_kwargs={"temperature": 0})
memory = StructuredMemory(llm)

# ----------------------------
# 3. 定义工具函数
# ----------------------------
def query_database(query: str) -> str:
    """查询订单、用户等结构化数据"""
    db = SQLDatabase.from_uri(f"sqlite:///{DB_PATH}")
    agent = create_sql_agent(llm=llm, db=db, agent_type="openai-tools")
    try:
        result = agent.invoke({"input": query})
        return result["output"]
    except Exception as e:
        return f"数据库查询失败: {str(e)}"


def query_user_database(query: str) -> str:
    """查询订单、用户等结构化数据"""
    # 1. 从对话历史中提取用户身份
    user_name = memory.extract_last_user_name()
    # 2. 改写用户查询，显式包含用户名
    query = f"（当前用户姓名：{user_name}）{query}" if user_name else query
    # query = memory.resolve_context_reference(query)
    print(f"[DB 调试] 增强后查询: {query}")


    # 自定义 prompt，指导 Agent 如何查用户
    prompt = ChatPromptTemplate.from_messages([
        ("system", "你是一个订单查询助手。数据库包含 users(id, name) 和 orders(user_id, product, status) 表。\n"
                   "当用户提到姓名（如'张三'），请先从 users 表查 id，再关联 orders 表。\n"
                   "只用简洁明确的中文返回最终答案，不要输出 SQL 信息。"),
        ("human", "{input}"),
        MessagesPlaceholder("agent_scratchpad")
    ])

    db = SQLDatabase.from_uri(f"sqlite:///{DB_PATH}")
    agent = create_sql_agent(llm=llm, db=db, extra_prompt_messages=prompt.messages, agent_type="openai-tools")
    try:
        result = agent.invoke({"input": query})
        return result["output"]
    except Exception as e:
        return f"数据库查询失败: {str(e)}"



def query_knowledge_base(query: str) -> str:
    """查询退换货政策、产品说明等非结构化知识"""
    retriever = init_rag()
    docs = retriever.invoke(query)
    context = "\n\n".join([doc.page_content for doc in docs])
    if not context.strip():
        return "知识库中未找到相关信息。"
    # 使用 LLM 生成自然语言回答
    prompt = f"你是一个客服，根据以下资料回答问题：\n\n{context}\n\n问题：{query}\n回答："
    response = llm.invoke(prompt)
    return response.content


# ----------------------------
# 4. 创建混合 Agent，指定 Tool
# ----------------------------
def create_hybrid_agent():
    tools = [
        Tool(
            name="订单与用户查询",
            func=query_user_database,
            description="用于查询用户的订单状态、购买记录、个人信息等结构化数据。"
        ),
        Tool(
            name="客服知识库查询",
            func=query_knowledge_base,
            description="用于查询退换货政策、产品使用说明、常见问题等非结构化知识。"
        )
    ]

    # Agent 系统提示
    prompt = ChatPromptTemplate.from_messages([
        ("system", "你是一个智能客服助手。请根据用户问题选择合适的工具：\n"
                   "- 如果问题涉及订单、发货、用户信息等，请使用‘订单与用户查询’工具。\n"
                   "- 如果问题涉及退货、政策、产品说明等，请使用‘客服知识库查询’工具。\n"
                   "请用简洁、友好的中文回答。"),
        # MessagesPlaceholder("chat_history"),  # 记忆注入点，ConversationSummaryMemory 中 return_messages=True 时可用
        ("human", "{input}"),
        MessagesPlaceholder("agent_scratchpad")
    ])

    agent = create_openai_tools_agent(llm, tools, prompt)
    executor = AgentExecutor(
        agent=agent,
        tools=tools,
        memory=memory.summary_memory,  # 绑定记忆
        verbose=False,  # 是否调试
        handle_parsing_errors=True)
    return executor


# ----------------------------
# 5. 主程序
# ----------------------------
def main():
    init_database()
    print("智能客服机器人（数据库 + RAG 知识库 + 多轮记忆）已启动！")
    print("你可以提问：")
    print("  - 张三最近订单状态？")
    print("  - 退货政策是什么？")
    print("  - 蓝牙耳机怎么用？")
    print("输入 'quit' 退出。\n")

    agent = create_hybrid_agent()

    while True:
        user_input = input("用户: ").strip()
        if not user_input:
            continue

        if user_input and user_input.lower() in {"quit", "exit"}:
            print("再见！")
            break

        try:
            response = agent.invoke({"input": user_input})

            print("智能客服:", response["output"])
        except Exception as e:
            error_msg = "抱歉，我暂时无法处理这个问题，需要人工介入。"
            print("智能客服:", error_msg, str(e))
            traceback.print_exc()  # 打印完整的异常堆栈


if __name__ == "__main__":
    main()
