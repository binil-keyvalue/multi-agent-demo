"""
Example 3: Shared Full History (Scratchpad)
Agents share their complete thought process including intermediate steps
"""

from typing import TypedDict, Annotated, Sequence
from langchain_groq import ChatGroq
from langgraph.graph import StateGraph, START, END
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage, ToolMessage
from langgraph.graph.message import add_messages
from dotenv import load_dotenv
import os
import operator
load_dotenv()

# Define state with shared message history
class SharedHistoryState(TypedDict):
    messages: Annotated[Sequence[BaseMessage], add_messages]
    task: str

# Initialize the model
model = ChatGroq(model=os.getenv("GROQ_MODEL", "llama-3.1-8b-instant"), temperature=0.7)

def data_collector_agent(state: SharedHistoryState) -> dict:
    """Agent that collects data and shares its thought process"""
    messages = []
    
    # Step 1: Initial thinking (shared)
    thinking_msg = AIMessage(
        content="[Data Collector - Thinking]: I need to gather relevant data points for this task.",
        name="data_collector"
    )
    messages.append(thinking_msg)
    
    # Step 2: Data collection process (shared)
    process_msg = AIMessage(
        content="[Data Collector - Process]: Searching databases... Found 3 relevant datasets.",
        name="data_collector"
    )
    messages.append(process_msg)
    
    # Step 3: Final result (shared)
    prompt = f"As a data collector, provide key data points for: {state['task']}"
    response = model.invoke([HumanMessage(content=prompt)])
    
    result_msg = AIMessage(
        content=f"[Data Collector - Result]: {response.content}",
        name="data_collector"
    )
    messages.append(result_msg)
    
    return {"messages": messages}

def processor_agent(state: SharedHistoryState) -> dict:
    """Agent that processes data and can see all previous thinking"""
    messages = []
    
    # Can see and reference the full thought process of previous agent
    full_history = "\n".join([msg.content for msg in state['messages']])
    
    # Step 1: Acknowledge previous thinking
    ack_msg = AIMessage(
        content=f"[Processor - Thinking]: I can see the data collector's full process. " \
                f"Total messages in history: {len(state['messages'])}",
        name="processor"
    )
    messages.append(ack_msg)
    
    # Step 2: Processing steps (shared)
    process_msg = AIMessage(
        content="[Processor - Process]: Applying transformations and validations...",
        name="processor"
    )
    messages.append(process_msg)
    
    # Step 3: Analysis based on full history
    prompt = f"As a data processor, analyze this complete history:\n{full_history}\n" \
             f"Provide processing insights."
    response = model.invoke([HumanMessage(content=prompt)])
    
    result_msg = AIMessage(
        content=f"[Processor - Result]: {response.content}",
        name="processor"
    )
    messages.append(result_msg)
    
    return {"messages": messages}

def reporter_agent(state: SharedHistoryState) -> dict:
    """Agent that creates report seeing all thinking and intermediate steps"""
    # Access complete scratchpad/history
    full_history = state['messages']
    
    thinking_steps = [msg for msg in full_history if "Thinking" in msg.content]
    process_steps = [msg for msg in full_history if "Process" in msg.content]
    results = [msg for msg in full_history if "Result" in msg.content]
    
    report = f"""[Reporter - Final Report]:
    Total thinking steps shared: {len(thinking_steps)}
    Total process steps shared: {len(process_steps)}
    Total results shared: {len(results)}
    
    Full transparency achieved - all agents' thought processes are visible.
    This enables better coordination but increases message history size.
    """
    
    return {"messages": [AIMessage(content=report, name="reporter")]}

# Build the graph
def create_shared_history_workflow():
    builder = StateGraph(SharedHistoryState)
    
    # Add nodes
    builder.add_node("data_collector", data_collector_agent)
    builder.add_node("processor", processor_agent)
    builder.add_node("reporter", reporter_agent)
    
    # Define flow
    builder.add_edge(START, "data_collector")
    builder.add_edge("data_collector", "processor")
    builder.add_edge("processor", "reporter")
    builder.add_edge("reporter", END)
    
    return builder.compile()

# Example usage
if __name__ == "__main__":
    workflow = create_shared_history_workflow()
    
    initial_state = {
        "messages": [],
        "task": "Analyze customer satisfaction trends"
    }
    
    print("=== Shared Full History (Scratchpad) Example ===\n")
    print("All agents share their complete thought process\n")
    
    result = workflow.invoke(initial_state)
    
    print("Complete Shared History:")
    print("-" * 50)
    for i, msg in enumerate(result["messages"], 1):
        print(f"{i}. {msg.content}\n")
