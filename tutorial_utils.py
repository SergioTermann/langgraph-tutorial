"""教程公共工具：统一获取聊天模型。

- 设置了 ANTHROPIC_API_KEY 时，返回真实的 Claude 模型（langchain-anthropic 的 ChatAnthropic）。
- 否则返回一个「离线模拟模型」FakeChatModel，让所有 notebook 在没有 API Key 时也能完整运行，
  方便你先把 LangGraph 的机制学明白，再接入真模型。
"""

from __future__ import annotations

import json
import os
import re
import uuid
from typing import Any, Callable, Iterator, Optional, Sequence

from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult
from langchain_core.tools import BaseTool
from langchain_core.utils.function_calling import convert_to_openai_tool

DEFAULT_MODEL = "claude-opus-5-5"

# 规则函数签名：(messages, tool_names) -> AIMessage | None
Rule = Callable[[list[BaseMessage], list[str]], Optional[AIMessage]]


def has_api_key() -> bool:
    return bool(os.environ.get("ANTHROPIC_API_KEY"))


def tool_call(name: str, **args: Any) -> dict:
    """构造一个工具调用（给模拟模型的规则使用）。"""
    return {"name": name, "args": args, "id": f"call_{uuid.uuid4().hex[:8]}", "type": "tool_call"}


def _last_human_text(messages: list[BaseMessage]) -> str:
    for m in reversed(messages):
        if isinstance(m, HumanMessage):
            return m.content if isinstance(m.content, str) else str(m.content)
    return ""


class FakeChatModel(BaseChatModel):
    """一个可预测的离线聊天模型。

    决策顺序：
    1. 依次尝试用户提供的 rules，第一个返回 AIMessage 的规则生效；
    2. 如果最后一条是 ToolMessage —— 把工具结果整理成最终回答；
    3. 否则给出一句「模拟回复」。
    """

    rules: list[Any] = []
    tool_names: list[str] = []
    prefix: str = "（模拟模型）"

    @property
    def _llm_type(self) -> str:
        return "fake-chat-model"

    def bind_tools(self, tools: Sequence[Any], **kwargs: Any) -> "FakeChatModel":
        names = []
        for t in tools:
            if isinstance(t, BaseTool):
                names.append(t.name)
            else:
                names.append(convert_to_openai_tool(t)["function"]["name"])
        return self.model_copy(update={"tool_names": names})

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: Optional[list[str]] = None,
        run_manager: Optional[CallbackManagerForLLMRun] = None,
        **kwargs: Any,
    ) -> ChatResult:
        msg = self._decide(list(messages))
        return ChatResult(generations=[ChatGeneration(message=msg)])

    def _stream(
        self,
        messages: list[BaseMessage],
        stop: Optional[list[str]] = None,
        run_manager: Optional[CallbackManagerForLLMRun] = None,
        **kwargs: Any,
    ) -> Iterator[ChatGenerationChunk]:
        """逐字流式输出，用于演示 token 级流式。"""
        msg = self._decide(list(messages))
        if msg.tool_calls:
            chunk = AIMessageChunk(
                content=msg.content,
                tool_call_chunks=[
                    {"name": c["name"], "args": json.dumps(c["args"], ensure_ascii=False), "id": c["id"], "index": i}
                    for i, c in enumerate(msg.tool_calls)
                ],
            )
            yield ChatGenerationChunk(message=chunk)
            return
        text = msg.content if isinstance(msg.content, str) else str(msg.content)
        for i in range(0, len(text), 2):
            piece = text[i : i + 2]
            yield ChatGenerationChunk(message=AIMessageChunk(content=piece))

    def _decide(self, messages: list[BaseMessage]) -> AIMessage:
        for rule in self.rules:
            out = rule(messages, self.tool_names)
            if out is not None:
                return out
        if messages and isinstance(messages[-1], ToolMessage):
            # 收集本轮所有连续的工具结果
            results = []
            for m in reversed(messages):
                if not isinstance(m, ToolMessage):
                    break
                results.append(f"{m.name} → {m.content}")
            results.reverse()
            return AIMessage(content=self.prefix + "根据工具结果：" + "；".join(results))
        text = _last_human_text(messages)
        return AIMessage(content=f"{self.prefix}我收到了你的消息：「{text}」")


def get_llm(rules: Optional[list[Rule]] = None, **kwargs: Any) -> BaseChatModel:
    """返回聊天模型。有 API Key 用 Claude，否则用离线模拟模型。

    rules 只对模拟模型生效，用来模拟「什么时候该调用哪个工具」。
    """
    if has_api_key():
        from langchain_anthropic import ChatAnthropic

        return ChatAnthropic(model=kwargs.pop("model", DEFAULT_MODEL), max_tokens=kwargs.pop("max_tokens", 4096), **kwargs)
    return FakeChatModel(rules=rules or [])


def show_graph(graph) -> None:
    """在 notebook 中展示图结构：优先 PNG（需要联网渲染），失败则打印 Mermaid 文本。"""
    try:
        from IPython.display import Image, display

        display(Image(graph.get_graph().draw_mermaid_png()))
    except Exception:
        print(graph.get_graph().draw_mermaid())


def pretty(messages: Sequence[BaseMessage]) -> None:
    """简洁地打印一组消息。"""
    for m in messages:
        role = type(m).__name__.replace("Message", "")
        extra = ""
        if isinstance(m, AIMessage) and m.tool_calls:
            extra = "  ⟶ 工具调用: " + json.dumps(
                [{"name": c["name"], "args": c["args"]} for c in m.tool_calls], ensure_ascii=False
            )
        content = m.content if isinstance(m.content, str) else json.dumps(m.content, ensure_ascii=False)
        print(f"[{role:>6}] {content}{extra}")


def extract_numbers(text: str) -> list[float]:
    return [float(x) for x in re.findall(r"-?\d+(?:\.\d+)?", text)]
