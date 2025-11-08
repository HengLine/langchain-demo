本系统基于 LangChain + Qwen API（DashScope） 构建，采用多种编排方式，融合结构化数据与非结构化知识，实现智能问答功能。
- 查询结构化数据（如订单状态 → SQL 数据库）
- 回答非结构化问题（如退换货政策、产品说明 → 知识库文档 + RAG）
- 自动判断用户问题该走哪条路径（Agent 智能路由）

若问题涉及订单/用户/状态 → 调用 SQL DB 工具
若问题涉及政策/说明/FAQ → 调用 RAG 知识库工具

1. 接入本地数据库（例如 SQLite 或 PostgreSQL）；
2. 根据用户问题查询数据库（比如订单状态、用户信息等）；
3. 以自然语言回答用户，而非返回原始 SQL 或数据。


每个智能体说明：
- hybrid_bot_agent 为单体智能体，集成多种能力，支持多轮对话。
- hybrid_memory_bot_agent 为具备记忆功能的智能体，自动摘要记忆，支持多轮对话。
- hybrid_langgraph_multi_agent 为通过 langgraph 的多智能体协作实现的智能客服。
- hybrid_langgraph_summarized_multi_agent 为通过 langgraph 的多智能体协作实现的具备记忆功能、上下文理解的智能客服。
- hybrid_chain_multi_agent 为采用 Chain 编排 实现多能力融合的智能客服。



