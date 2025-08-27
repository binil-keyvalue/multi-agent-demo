"""
Example 7: Handoff Representation in Message History
Different ways to represent agent handoffs in the conversation
"""

from typing import TypedDict, Annotated, Sequence, Literal
from langchain_groq import ChatGroq
from langgraph.graph import StateGraph, START, END
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage, ToolMessage
from langgraph.graph.message import add_messages
from langchain_core.tools import tool
from langgraph.types import Command
from dotenv import load_dotenv
import os
import json
load_dotenv()

# Define state with message history
class HandoffState(TypedDict):
    messages: Annotated[Sequence[BaseMessage], add_messages]
    current_agent: str
    task: str

# Initialize the model
model = ChatGroq(model=os.getenv("GROQ_MODEL", "llama-3.1-8b-instant"), temperature=0.7)

# Method 1: Handoff with Tool Messages (Recommended)
def agent_with_tool_handoff(state: HandoffState) -> dict:
    """Agent that uses tool calls for handoffs with corresponding tool messages"""
    messages = []
    
    # Agent does its work
    agent_work = AIMessage(
        content=f"[{state['current_agent']}]: Completed initial analysis of {state['task']}",
        name=state['current_agent']
    )
    messages.append(agent_work)
    
    # Create handoff as a tool call
    handoff_tool_call = AIMessage(
        content="",
        name=state['current_agent'],
        tool_calls=[{
            "id": "call_123",
            "name": "transfer_to_agent",
            "args": {"target_agent": "specialist_agent", "reason": "Needs specialized processing"}
        }]
    )
    messages.append(handoff_tool_call)
    
    # Add corresponding tool message (important for LLM compatibility)
    tool_response = ToolMessage(
        content="Successfully transferred to specialist_agent",
        tool_call_id="call_123",
        name="transfer_to_agent"
    )
    messages.append(tool_response)
    
    return {
        "messages": messages,
        "current_agent": "specialist_agent"
    }

# Method 2: Handoff without Tool Messages (Removing AI message)
def agent_with_removed_handoff(state: HandoffState) -> dict:
    """Agent that removes handoff tool calls from history"""
    messages = []
    
    # Agent work
    agent_work = AIMessage(
        content=f"[{state['current_agent']}]: Processing request: {state['task']}",
        name=state['current_agent']
    )
    messages.append(agent_work)
    
    # Internal handoff (will be removed from final history)
    # This is tracked separately but not added to messages
    handoff_internal = {
        "type": "handoff",
        "from": state['current_agent'],
        "to": "next_agent",
        "timestamp": "2024-01-01T10:00:00"
    }
    
    # Add a transition message instead
    transition_msg = AIMessage(
        content=f"[System]: Transferring from {state['current_agent']} to next_agent",
        name="system"
    )
    messages.append(transition_msg)
    
    return {
        "messages": messages,
        "current_agent": "next_agent"
    }

# Method 3: Explicit Handoff Messages
def agent_with_explicit_handoff(state: HandoffState) -> dict:
    """Agent that uses explicit handoff messages in content"""
    messages = []
    
    # Agent work
    agent_work = AIMessage(
        content=f"[{state['current_agent']}]: Initial processing complete for: {state['task']}",
        name=state['current_agent']
    )
    messages.append(agent_work)
    
    # Explicit handoff in message content
    handoff_msg = AIMessage(
        content=f"<handoff>\n"
                f"  <from>{state['current_agent']}</from>\n"
                f"  <to>reviewer_agent</to>\n"
                f"  <reason>Ready for review</reason>\n"
                f"  <context>Initial processing complete, needs validation</context>\n"
                f"</handoff>",
        name=state['current_agent']
    )
    messages.append(handoff_msg)
    
    return {
        "messages": messages,
        "current_agent": "reviewer_agent"
    }

# Method 4: Handoff with Metadata
def agent_with_metadata_handoff(state: HandoffState) -> dict:
    """Agent that includes handoff information in message metadata"""
    messages = []
    
    # Agent work with metadata
    agent_work = AIMessage(
        content=f"[{state['current_agent']}]: Analysis complete",
        name=state['current_agent'],
        additional_kwargs={
            "handoff_metadata": {
                "next_agent": "final_agent",
                "handoff_type": "sequential",
                "priority": "high",
                "context_preserved": True
            }
        }
    )
    messages.append(agent_work)
    
    # Handoff acknowledgment
    handoff_ack = AIMessage(
        content=f"[System]: Handoff metadata recorded - transferring to final_agent with high priority",
        name="system"
    )
    messages.append(handoff_ack)
    
    return {
        "messages": messages,
        "current_agent": "final_agent"
    }

def specialist_agent(state: HandoffState) -> dict:
    """Specialist agent that receives handoffs"""
    # Check for different handoff types in history
    handoff_info = "No specific handoff info"
    
    for msg in state['messages']:
        if hasattr(msg, 'tool_calls') and msg.tool_calls:
            handoff_info = f"Received via tool call: {msg.tool_calls[0]['args']}"
        elif "<handoff>" in msg.content:
            handoff_info = "Received via explicit handoff message"
        elif hasattr(msg, 'additional_kwargs') and 'handoff_metadata' in msg.additional_kwargs:
            handoff_info = f"Received with metadata: {msg.additional_kwargs['handoff_metadata']}"
    
    response = AIMessage(
        content=f"[Specialist]: Received handoff. {handoff_info}. Processing specialized task.",
        name="specialist"
    )
    
    return {"messages": [response]}

def final_report_agent(state: HandoffState) -> dict:
    """Agent that reports on handoff patterns in the conversation"""
    # Analyze handoff patterns
    tool_handoffs = sum(1 for msg in state['messages'] 
                       if hasattr(msg, 'tool_calls') and msg.tool_calls)
    explicit_handoffs = sum(1 for msg in state['messages'] 
                          if "<handoff>" in msg.content)
    metadata_handoffs = sum(1 for msg in state['messages'] 
                          if hasattr(msg, 'additional_kwargs') 
                          and 'handoff_metadata' in msg.additional_kwargs)
    
    report = f"""[Final Report - Handoff Patterns]:
    
    Total Messages: {len(state['messages'])}
    
    Handoff Methods Used:
    1. Tool Call Handoffs: {tool_handoffs}
       - Includes AI message with tool_calls + ToolMessage
       - Most compatible with LLM providers
    
    2. Explicit Handoffs: {explicit_handoffs}
       - Uses structured text in message content
       - Clear and readable in history
    
    3. Metadata Handoffs: {metadata_handoffs}
       - Stores handoff info in additional_kwargs
       - Preserves context without cluttering content
    
    4. System Messages: {sum(1 for msg in state['messages'] if msg.name == 'system')}
       - Used for transition notifications
    
    Best Practice: Use Tool Messages (Method 1) for compatibility
    Alternative: Use explicit handoff messages for clarity
    """
    
    return {"messages": [AIMessage(content=report, name="reporter")]}

# Build the graph demonstrating different handoff methods
def create_handoff_workflow():
    builder = StateGraph(HandoffState)
    
    # Add nodes for different handoff methods
    builder.add_node("method1_tool", agent_with_tool_handoff)
    builder.add_node("method2_removed", agent_with_removed_handoff)
    builder.add_node("method3_explicit", agent_with_explicit_handoff)
    builder.add_node("method4_metadata", agent_with_metadata_handoff)
    builder.add_node("specialist", specialist_agent)
    builder.add_node("reporter", final_report_agent)
    
    # Create a flow that demonstrates all methods
    builder.add_edge(START, "method1_tool")
    builder.add_edge("method1_tool", "method2_removed")
    builder.add_edge("method2_removed", "method3_explicit")
    builder.add_edge("method3_explicit", "method4_metadata")
    builder.add_edge("method4_metadata", "specialist")
    builder.add_edge("specialist", "reporter")
    builder.add_edge("reporter", END)
    
    return builder.compile()

# Example usage
if __name__ == "__main__":
    workflow = create_handoff_workflow()
    
    initial_state = {
        "messages": [],
        "current_agent": "initial_agent",
        "task": "Analyze customer feedback and generate insights"
    }
    
    print("=== Handoff Representation Example ===\n")
    print("Demonstrating different ways to represent handoffs in message history\n")
    
    result = workflow.invoke(initial_state)
    
    print("Message History with Different Handoff Representations:")
    print("-" * 50)
    for i, msg in enumerate(result["messages"], 1):
        print(f"{i}. ", end="")
        if hasattr(msg, 'tool_calls') and msg.tool_calls:
            print(f"[TOOL CALL] {msg.name}: {json.dumps(msg.tool_calls[0], indent=2)}")
        elif isinstance(msg, ToolMessage):
            print(f"[TOOL RESPONSE] {msg.content}")
        else:
            # Truncate long messages for display
            content = msg.content[:200] + "..." if len(msg.content) > 200 else msg.content
            print(f"{content}")
        
        if hasattr(msg, 'additional_kwargs') and msg.additional_kwargs:
            print(f"   Metadata: {msg.additional_kwargs}")
        print()
