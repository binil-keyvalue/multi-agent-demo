"""
Example 5: Agent-Specific Message Histories
Each agent maintains its own view of the conversation history
"""

from typing import TypedDict, Annotated, Sequence, List
from langchain_groq import ChatGroq
from langgraph.graph import StateGraph, START, END
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage
from langgraph.graph.message import add_messages
from dotenv import load_dotenv
import os
import operator
load_dotenv()

# Define state with agent-specific message histories
class AgentSpecificState(TypedDict):
    # Shared channel for coordination
    shared_messages: Annotated[Sequence[BaseMessage], add_messages]
    
    # Agent-specific message histories (their "view" of the conversation)
    sales_agent_messages: Annotated[Sequence[BaseMessage], add_messages]
    tech_agent_messages: Annotated[Sequence[BaseMessage], add_messages]
    support_agent_messages: Annotated[Sequence[BaseMessage], add_messages]
    
    customer_query: str

# Initialize the model
model = ChatGroq(model=os.getenv("GROQ_MODEL", "llama-3.1-8b-instant"), temperature=0.7)

def sales_agent(state: AgentSpecificState) -> dict:
    """Sales agent with its own message history"""
    # Build sales agent's view of conversation
    sales_context = state.get('sales_agent_messages', [])
    
    # Add customer query to agent's view if not already there
    if not sales_context:
        sales_context = [HumanMessage(content=f"Customer: {state['customer_query']}")]
    
    # Sales agent's response based on its view
    prompt = "You are a sales agent. Based on the customer query, provide sales information. Keep it brief."
    response = model.invoke(sales_context + [HumanMessage(content=prompt)])
    
    sales_message = AIMessage(
        content=f"[Sales]: {response.content}",
        name="sales"
    )
    
    # Update both shared and agent-specific histories
    return {
        "shared_messages": [sales_message],
        "sales_agent_messages": sales_context + [sales_message]
    }

def tech_agent(state: AgentSpecificState) -> dict:
    """Technical agent with its own filtered view"""
    # Tech agent filters out sales-specific messages from shared history
    tech_relevant_msgs = [
        msg for msg in state.get('shared_messages', [])
        if "[Sales]" not in msg.content or "technical" in msg.content.lower()
    ]
    
    # Build tech agent's view
    tech_context = state.get('tech_agent_messages', [])
    if not tech_context:
        tech_context = [HumanMessage(content=f"Customer: {state['customer_query']}")]
    
    # Tech response
    prompt = "You are a technical expert. Provide technical specifications or details. Be concise."
    response = model.invoke(tech_context + [HumanMessage(content=prompt)])
    
    tech_message = AIMessage(
        content=f"[Tech]: {response.content}",
        name="tech"
    )
    
    # Store in tech-specific history with technical context
    tech_internal_note = AIMessage(
        content="[Tech Internal]: Stored technical specifications for future reference",
        name="tech_internal"
    )
    
    return {
        "shared_messages": [tech_message],  # Only share main response
        "tech_agent_messages": tech_context + [tech_message, tech_internal_note]  # Keep internal notes
    }

def support_agent(state: AgentSpecificState) -> dict:
    """Support agent that combines inputs but maintains own history"""
    # Support agent sees shared messages but maintains its own complete history
    support_context = state.get('support_agent_messages', [])
    
    if not support_context:
        support_context = [HumanMessage(content=f"Customer: {state['customer_query']}")]
    
    # Add relevant shared messages to context
    for msg in state.get('shared_messages', []):
        if msg not in support_context:
            support_context.append(msg)
    
    # Create comprehensive support response
    prompt = "You are a support agent. Synthesize all information and provide helpful guidance."
    response = model.invoke(support_context + [HumanMessage(content=prompt)])
    
    support_message = AIMessage(
        content=f"[Support]: {response.content}",
        name="support"
    )
    
    # Support keeps everything in its history
    return {
        "shared_messages": [support_message],
        "support_agent_messages": support_context + [support_message]
    }

def coordinator(state: AgentSpecificState) -> dict:
    """Coordinator that reports on different agent views"""
    report = f"""[Coordinator Report]:
    
    Customer Query: {state['customer_query']}
    
    Agent-Specific History Lengths:
    - Sales Agent Messages: {len(state.get('sales_agent_messages', []))}
    - Tech Agent Messages: {len(state.get('tech_agent_messages', []))}
    - Support Agent Messages: {len(state.get('support_agent_messages', []))}
    - Shared Messages: {len(state.get('shared_messages', []))}
    
    Key Insight: Each agent maintains its own conversation history.
    - Sales sees: Customer interactions and sales-related context
    - Tech sees: Technical queries and keeps internal technical notes
    - Support sees: Everything to provide comprehensive help
    
    This pattern allows agents to:
    1. Filter irrelevant information
    2. Keep private internal notes
    3. Maintain context for future interactions
    """
    
    return {"shared_messages": [AIMessage(content=report, name="coordinator")]}

# Build the graph
def create_agent_specific_workflow():
    builder = StateGraph(AgentSpecificState)
    
    # Add nodes
    builder.add_node("sales", sales_agent)
    builder.add_node("tech", tech_agent)
    builder.add_node("support", support_agent)
    builder.add_node("coordinator", coordinator)
    
    # Define flow - parallel processing then coordination
    builder.add_edge(START, "sales")
    builder.add_edge(START, "tech")
    builder.add_edge("sales", "support")
    builder.add_edge("tech", "support")
    builder.add_edge("support", "coordinator")
    builder.add_edge("coordinator", END)
    
    return builder.compile()

# Example usage
if __name__ == "__main__":
    workflow = create_agent_specific_workflow()
    
    initial_state = {
        "shared_messages": [],
        "sales_agent_messages": [],
        "tech_agent_messages": [],
        "support_agent_messages": [],
        "customer_query": "I need a laptop for video editing with good warranty options"
    }
    
    print("=== Agent-Specific Message Histories Example ===\n")
    print("Each agent maintains its own view of the conversation\n")
    
    result = workflow.invoke(initial_state)
    
    print("Shared Messages:")
    print("-" * 50)
    for msg in result["shared_messages"]:
        print(f"{msg.content}\n")
    
    print("\nAgent-Specific Histories:")
    print("-" * 50)
    print(f"Sales History Length: {len(result.get('sales_agent_messages', []))}")
    print(f"Tech History Length: {len(result.get('tech_agent_messages', []))}")
    print(f"Support History Length: {len(result.get('support_agent_messages', []))}")
