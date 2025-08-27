"""
Example 1: Explicit Control Flow
Agents are connected with predefined edges - deterministic workflow
"""

from typing import TypedDict, Annotated, Sequence
from langchain_groq import ChatGroq
from langgraph.graph import StateGraph, START, END
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage
from langgraph.checkpoint.memory import MemorySaver
from dotenv import load_dotenv
import os
import operator
import uuid
load_dotenv()

# Define the state that will be shared between agents
class AgentState(TypedDict):
    messages: Annotated[Sequence[BaseMessage], operator.add]
    current_task: str

# Initialize the model
model = ChatGroq(model=os.getenv("GROQ_MODEL", "llama-3.1-8b-instant"), temperature=0.7)

def research_agent(state: AgentState) -> dict:
    """Research agent that gathers information"""
    prompt = f"You are a research agent. Task: {state['current_task']}. " \
             f"Provide research findings in 2-3 sentences."
    
    response = model.invoke([
        HumanMessage(content=prompt)
    ])
    
    # Add agent name to message
    message = AIMessage(
        content=f"[Research Agent]: {response.content}",
        name="research_agent"
    )
    
    return {"messages": [message]}

def analysis_agent(state: AgentState) -> dict:
    """Analysis agent that analyzes the research"""
    # Get the last research message
    research_findings = state['messages'][-1].content if state['messages'] else "No research available"
    
    prompt = f"You are an analysis agent. Based on this research: {research_findings}, " \
             f"provide a brief analysis in 2-3 sentences."
    
    response = model.invoke([
        HumanMessage(content=prompt)
    ])
    
    message = AIMessage(
        content=f"[Analysis Agent]: {response.content}",
        name="analysis_agent"
    )
    
    return {"messages": [message]}

def summary_agent(state: AgentState) -> dict:
    """Summary agent that creates final summary"""
    # Get all previous messages
    all_messages = "\n".join([msg.content for msg in state['messages']])
    
    prompt = f"You are a summary agent. Based on all previous work:\n{all_messages}\n" \
             f"Create a final summary in 2-3 sentences."
    
    response = model.invoke([
        HumanMessage(content=prompt)
    ])
    
    message = AIMessage(
        content=f"[Summary Agent]: {response.content}",
        name="summary_agent"
    )
    
    return {"messages": [message]}

# Build the graph with explicit control flow
def create_explicit_workflow(with_checkpointer=True):
    builder = StateGraph(AgentState)
    
    # Add nodes (agents)
    builder.add_node("research", research_agent)
    builder.add_node("analysis", analysis_agent)
    builder.add_node("summary", summary_agent)
    
    # Define explicit control flow with edges
    # The order is predetermined: research -> analysis -> summary
    builder.add_edge(START, "research")
    builder.add_edge("research", "analysis")
    builder.add_edge("analysis", "summary")
    builder.add_edge("summary", END)
    
    # Add checkpointer for LangGraph Studio support
    if with_checkpointer:
        checkpointer = MemorySaver()
        return builder.compile(checkpointer=checkpointer)
    return builder.compile()

# Example usage
if __name__ == "__main__":
    # Create workflow with checkpointer for LangGraph Studio
    workflow = create_explicit_workflow(with_checkpointer=True)
    
    # Run the workflow with thread_id for state tracking
    initial_state = {
        "messages": [],
        "current_task": "Research the benefits of renewable energy"
    }
    
    # Create a thread_id for this conversation
    thread_id = str(uuid.uuid4())
    config = {"configurable": {"thread_id": thread_id}}
    
    print("=== Explicit Control Flow Example ===")
    print("Workflow: Research → Analysis → Summary (predetermined)")
    print(f"Thread ID (for LangGraph Studio): {thread_id}\n")
    
    # Invoke with config for state tracking
    result = workflow.invoke(initial_state, config)
    
    print("Final Messages:")
    print("-" * 50)
    for msg in result["messages"]:
        print(f"{msg.content}\n")
    
    # Show state history for debugging
    print("\nState History (for debugging):")
    print("-" * 50)
    for state in workflow.get_state_history(config):
        print(f"Step: {state.metadata.get('step', 'N/A')}")
        print(f"State Keys: {list(state.values.keys())}")
        print()
