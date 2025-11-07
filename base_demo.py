"""
@FileName: base_demo.py
@Description: 
@Author: HengLine
@Time: 2025/11/6 15:38
"""
# 安装依赖
# pip install langchain langchain-community langchain-openai langchain-chroma pypdf

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_chroma import Chroma
from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate

# 1. 加载文档
loader = PyPDFLoader("C:\\Users\\haeng\\Desktop\\大数据技术详解.pdf")
docs = loader.load()

# 2. 分块
text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
splits = text_splitter.split_documents(docs)

# 3. 嵌入并存入向量库
vectorstore = Chroma.from_documents(documents=splits
                                    , embedding=OllamaEmbeddings(base_url="http://localhost:11434", model="nomic-embed-text")
                                    , persist_directory="./data/chroma_db")

# 4. 创建检索器
retriever = vectorstore.as_retriever()

# 5. 构建问答链
llm = ChatOllama(base_url="http://localhost:11434", model="qwen3:0.6b", temperature=0)

system_prompt = (
    "你是一个乐于助人的智能助手，请根据以下上下文回答用户问题。"
    "\n\n"
    "{context}"
)
# 构建提示模板
prompt = ChatPromptTemplate.from_messages([
    ("system", system_prompt),
    ("human", "{input}"),
])

question_answer_chain = create_stuff_documents_chain(llm, prompt)
rag_chain = create_retrieval_chain(retriever, question_answer_chain)

# 6. 提问
response = rag_chain.invoke({"input": "总结一下这份文档主要讲了什么内容？"})
print(response["answer"])