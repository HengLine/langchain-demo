"""
@FileName: chain_qwen_bot.py
@Description: 
@Author: HengLine
@Time: 2025/11/7 16:01
"""
import os
import sqlite3
from dotenv import load_dotenv
########################## langchain
from langchain_community.chat_models import ChatTongyi
from langchain_community.embeddings import DashScopeEmbeddings
from langchain_chroma import Chroma
from langchain_community.document_loaders import DirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.utilities import SQLDatabase
from langchain.agents import create_openai_tools_agent, AgentExecutor
from langchain_community.agent_toolkits import create_sql_agent, SQLDatabaseToolkit
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableLambda

# ----------------------------
# 1. 初始化 & 环境
# ----------------------------
DB_PATH = "../data/customer_service.db"
KNOWLEDGE_DIR = "knowledge_base"
VECTOR_STORE_PATH = "../data/vectorstore"

# 加载 .env 文件中的环境变量
load_dotenv()

# 全局 LLM（用于路由 + General + RAG 生成）
llm = ChatTongyi(
    model=os.getenv("MODEL_NAME", "qwen-turbo"),        # 可选: qwen-turbo, qwen-plus, qwen-max, qwen-max-latest
    streaming=True,
    model_kwargs={"temperature": 0},
)

# ----------------------------
# 2. 初始化数据库
# ----------------------------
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

# ----------------------------
# 3. 初始化 RAG（Qwen Embedding）
# ----------------------------
def init_rag():
    embeddings = DashScopeEmbeddings(
        model="text-embedding-v1"
    )
    if os.path.exists(VECTOR_STORE_PATH):
        return Chroma(
            persist_directory=VECTOR_STORE_PATH,
            embedding_function=embeddings
        ).as_retriever(k=3)

    loader = DirectoryLoader(KNOWLEDGE_DIR, glob="*.txt")
    docs = loader.load()
    splits = RecursiveCharacterTextSplitter(chunk_size=300, chunk_overlap=50).split_documents(docs)
    vs = Chroma.from_documents(splits, embeddings, persist_directory=VECTOR_STORE_PATH)
    return vs.as_retriever(k=3)

# ----------------------------
# 4. 子系统实现（封装为 Runnable）
# ----------------------------

# --- 路由 Chain ---
router_prompt = ChatPromptTemplate.from_messages([
    ("system", "你是一个分类器，请严格输出以下三者之一：order_db, knowledge_base, general\n"
               "规则：\n"
               "- 涉及订单、用户、发货 → order_db\n"
               "- 涉及退货、政策、说明书 → knowledge_base\n"
               "- 其他 → general"),
    ("human", "问题：{input}")
])
router_chain = router_prompt | llm | StrOutputParser()

# --- DB Agent（封装为 Runnable）---
def get_db_response(query: str) -> str:
    db = SQLDatabase.from_uri(f"sqlite:///{DB_PATH}")
    agent = create_sql_agent(llm=llm, db=db, agent_type="openai-tools", handle_parsing_errors=True, verbose=True)

    try:
        return agent.invoke({"input": query})
    except Exception as e:
        return f"数据库查询失败：{str(e)}"

db_runnable = RunnableLambda(get_db_response)

# --- RAG Chain ---
def get_rag_response(query: str) -> str:
    retriever = init_rag()
    docs = retriever.invoke(query)
    context = "\n\n".join([d.page_content for d in docs])
    if not context.strip():
        return "知识库中未找到相关信息。"
    rag_prompt = ChatPromptTemplate.from_messages([
        ("system", "你是一个智能客服，请根据以下资料简洁回答用户问题。"),
        ("human", "资料：{context}\n\n问题：{query}")
    ])
    chain = rag_prompt | llm | StrOutputParser()
    return chain.invoke({"context": context, "query": query})

rag_runnable = RunnableLambda(get_rag_response)

# --- General Chain ---
general_prompt = ChatPromptTemplate.from_messages([
    ("system", "你是一个友好但功能有限的客服，无法访问订单或知识库。请礼貌回应用户的问题。"),
    ("human", "{input}")
])
general_chain = general_prompt | llm | StrOutputParser()

# ----------------------------
# 5. 主执行逻辑（Chain 风格路由）
# ----------------------------
def route_and_run(user_input: str) -> str:
    # Step 1: 路由
    route = router_chain.invoke({"input": user_input}).strip()
    print(f"[路由结果: {route}]")

    # Step 2: 根据路由调用对应子系统
    if route == "order_db":
        return db_runnable.invoke(user_input)
    elif route == "knowledge_base":
        return rag_runnable.invoke(user_input)
    else:
        return general_chain.invoke({"input": user_input})

# ----------------------------
# 6. 主程序
# ----------------------------
def main():
    init_database()
    print("基于 Chain  智能客服已启动！")

    while True:
        print("示例问题：")
        print("  - 张三的最新订单状态？")
        print("  - 能退货吗？")
        print("  - 你好！")
        print("输入 'quit' 退出。\n")
        user_input = input("用户: ").strip()
        if not user_input:
            continue

        if user_input and user_input.lower() in {"quit", "exit"}:
            break

        try:
            response = route_and_run(user_input)
            print("智能客服:", response)
        except Exception as e:
            print("智能客服: 系统错误，请稍后重试。", str(e))

if __name__ == "__main__":
    main()