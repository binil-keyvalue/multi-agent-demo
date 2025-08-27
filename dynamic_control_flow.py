"""
Example 2: Dynamic Control Flow with Command
LLM decides which agent to call next dynamically
"""

from typing import TypedDict, Annotated, Sequence, Literal
from langchain_groq import ChatGroq
from langgraph.graph import StateGraph, START, END
from langgraph.prebuilt import ToolNode
from langgraph.graph.message import add_messages
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage
from langchain_core.tools import tool
from langgraph.types import Command
from studio_utils import get_checkpointer, create_thread_config, print_state_history, print_studio_instructions
from dotenv import load_dotenv
import os
import operator
load_dotenv()

# Define the state
class AgentState(TypedDict):
    messages: Annotated[Sequence[BaseMessage], add_messages]
    next_agent: str

# Initialize the model
model = ChatGroq(model=os.getenv("GROQ_MODEL", "llama-3.1-8b-instant"), temperature=0.7)

def coordinator_agent(state: AgentState) -> Command[Literal["researcher", "analyst", "writer", "__end__"]]:
    """Coordinator agent that decides which agent to call next"""
    messages = state.get('messages', [])
    
    # Analyze the conversation to decide next step
    if not messages or len(messages) == 1:
        # First step: start with research
        return Command(goto="researcher")
    
    last_message = messages[-1].content if messages else ""
    
    # Dynamic decision based on content
    if "[Research Agent]" in last_message and "[Analysis Agent]" not in str(messages):
        return Command(goto="analyst")
    elif "[Analysis Agent]" in last_message and "[Writer Agent]" not in str(messages):
        return Command(goto="writer")
    else:
        return Command(goto="__end__")

def researcher_agent(state: AgentState) -> dict:
    """Research agent"""
    research_topic = state['messages'][-1].content
    prompt = f"You are a research agent. Research the topic mentioned in the conversation. {research_topic} " \
             "Provide 2-3 key findings."
    
    response = model.invoke([
        HumanMessage(content=prompt)
    ])
    
    message = AIMessage(
        content=f"[Research Agent]: {response.content}",
        name="researcher"
    )
    
    return {"messages": [message]}

def analyst_agent(state: AgentState) -> dict:
    """Analysis agent"""
    research = next((msg.content for msg in state['messages'] 
                    if "[Research Agent]" in msg.content), "No research found")
    
    prompt = f"You are an analysis agent. Analyze this research: {research}. " \
             f"Provide 2-3 analytical insights."
    
    response = model.invoke([
        HumanMessage(content=prompt)
    ])
    
    message = AIMessage(
        content=f"[Analysis Agent]: {response.content}",
        name="analyst"
    )
    
    return {"messages": [message]}

def writer_agent(state: AgentState) -> dict:
    """Writer agent"""
    all_content = "\n".join([msg.content for msg in state['messages'] 
                            if isinstance(msg, AIMessage)])
    
    prompt = f"You are a writer agent. Based on this content:\n{all_content}\n" \
             f"Write a brief conclusion in 2-3 sentences."
    
    response = model.invoke([
        HumanMessage(content=prompt)
    ])
    
    message = AIMessage(
        content=f"[Writer Agent]: {response.content}",
        name="writer"
    )
    
    return {"messages": [message]}

# Build the graph with dynamic control flow
def create_dynamic_workflow(with_checkpointer=True):
    builder = StateGraph(AgentState)
    
    # Add nodes
    builder.add_node("coordinator", coordinator_agent)
    builder.add_node("researcher", researcher_agent)
    builder.add_node("analyst", analyst_agent)
    builder.add_node("writer", writer_agent)
    
    # Start with coordinator
    builder.add_edge(START, "coordinator")
    
    # After each agent, go back to coordinator for next decision
    builder.add_edge("researcher", "coordinator")
    builder.add_edge("analyst", "coordinator")
    builder.add_edge("writer", "coordinator")
    
    # Add checkpointer for LangGraph Studio support
    if with_checkpointer:
        checkpointer = get_checkpointer("memory")
        return builder.compile(checkpointer=checkpointer)
    return builder.compile()

# Example usage
if __name__ == "__main__":
    # Create workflow with checkpointer
    workflow = create_dynamic_workflow(with_checkpointer=True)
    
    # Create configuration for state tracking
    config = create_thread_config()
    thread_id = config["configurable"]["thread_id"]
    
    initial_state = {
        "messages": [HumanMessage(content="Analyze the impact of artificial intelligence on healthcare")],
        "next_agent": ""
    }
    
    print("=== Dynamic Control Flow Example ===")
    print("Workflow: Coordinator dynamically decides next agent")
    print(f"Thread ID: {thread_id}\n")
    
    # Print studio instructions
    print_studio_instructions("dynamic_control_flow", thread_id)
    
    # Invoke with config
    result = workflow.invoke(initial_state, config)
    
    print("Message Flow:")
    print("-" * 50)
    for msg in result["messages"]:
        if isinstance(msg, HumanMessage):
            print(f"[User]: {msg.content}\n")
        else:
            print(f"{msg.content}\n")
    
    # Show state history
    print_state_history(workflow, config)
