# LangGraph 从 0 到精通（Jupyter 教程）

14 个循序渐进的 notebook，基于 **LangGraph 1.2 / LangChain 1.x**，默认模型为 Claude（`claude-opus-5-5`）。

| 章节 | 内容 |
|---|---|
| [00 导读与环境准备](00_导读与环境准备.ipynb) | LangGraph 是什么、课程路线、环境检查 |
| [01 第一张图](01_第一张图.ipynb) | State / Node / Edge、编译运行、可视化 |
| [02 状态深入](02_状态深入.ipynb) | Reducer、`add_messages`、Pydantic 状态、输入输出 schema、私有状态 |
| [03 条件边与循环](03_条件边与循环.ipynb) | 路由、循环、递归上限、`RemainingSteps`、`Command` |
| [04 接入大模型](04_接入大模型.ipynb) | 聊天模型、聊天机器人、消息裁剪、结构化输出、LLM 路由 |
| [05 工具与 Agent](05_工具与Agent.ipynb) | `@tool`、手写 ReAct、`ToolNode`、`create_agent`、`ToolRuntime` |
| [06 记忆与持久化](06_记忆与持久化.ipynb) | Checkpointer、thread、状态历史、SQLite、Store 长期记忆 |
| [07 人在回路](07_人在回路.ipynb) | `interrupt`、审批/编辑、工具审批、断点、时间旅行 |
| [08 流式输出](08_流式输出.ipynb) | values / updates / messages / custom / debug、子图流式、异步 |
| [09 并行与 Map-Reduce](09_并行与MapReduce.ipynb) | 超步模型、扇出扇入、`defer`、`Send` |
| [10 子图与多智能体](10_子图与多智能体.ipynb) | 子图、Supervisor、Handoff |
| [11 生产级特性](11_生产级特性.ipynb) | 重试、缓存、超时、`error_handler`、durability、Functional API |
| [12 实战项目](12_实战项目_研究助手.ipynb) | 带人工审批、并行研究、评审循环的研究助手 |
| [13 测试部署与最佳实践](13_测试部署与最佳实践.ipynb) | 测试、调试、LangSmith、部署、设计原则、常见坑 |

## 快速开始

```bash
source .venv/bin/activate          # 依赖已安装在 .venv 中
jupyter lab                        # 打开后选择内核 "Python (langgraph-tutorial)"
```

从零搭建环境：

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install langgraph langchain langchain-anthropic langgraph-checkpoint-sqlite jupyter
python -m ipykernel install --user --name langgraph-tutorial
```

## 关于 API Key

- 设置 `ANTHROPIC_API_KEY` 后，教程使用真实的 Claude。
- **未设置时**，`tutorial_utils.get_llm()` 会返回一个离线模拟模型（输出带“（模拟模型）”前缀），所有 notebook 依然可以完整运行，方便先学机制。
