import os
from typing import Literal

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from typing import Annotated, TypedDict


load_dotenv()


class AgentState(TypedDict):
    messages: Annotated[list, add_messages]


def call_model(state: AgentState) -> dict:
    model = ChatOpenAI(
        model=os.getenv("LLM_MODEL", "deepseek-v4-flash-free"),
        api_key=os.getenv("OPENCODE_ZEN_API_KEY"),
        base_url=os.getenv("LLM_BASE_URL", "https://opencode.ai/zen/v1"),
    )
    response = model.invoke(state["messages"])
    return {"messages": [response]}


def should_continue(state: AgentState) -> Literal["end", "continue"]:
    last_message = state["messages"][-1]
    if hasattr(last_message, "tool_calls") and last_message.tool_calls:
        return "continue"
    return "end"


def create_agent() -> StateGraph:
    graph = StateGraph(AgentState)

    graph.add_node("agent", call_model)
    graph.add_edge(START, "agent")
    graph.add_conditional_edges(
        "agent",
        should_continue,
        {"continue": "agent", "end": END},
    )

    return graph.compile()