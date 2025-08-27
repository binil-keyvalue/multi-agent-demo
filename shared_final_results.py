"""
Example 4: Shared Final Results Only
Agents have private scratchpads but only share final results
"""

from typing import TypedDict, Annotated, Sequence, List
from langchain_groq import ChatGroq
from langgraph.graph import StateGraph, START, END
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage
from langgraph.graph.message import add_messages
from studio_utils import get_checkpointer, create_thread_config, print_state_history, print_studio_instructions
from dotenv import load_dotenv
import os
import operator
load_dotenv()

# Define state with shared messages and private scratchpads
class FinalResultsState(TypedDict):
    shared_messages: Annotated[Sequence[BaseMessage], add_messages]  # Only final results
    researcher_scratchpad: List[str]  # Private to researcher
    analyzer_scratchpad: List[str]    # Private to analyzer
    task: str

# Initialize the model
model = ChatGroq(model=os.getenv("GROQ_MODEL", "llama-3.1-8b-instant"), temperature=0.7)

def research_agent(state: FinalResultsState) -> dict:
    """Research agent with private scratchpad"""
    # Private thinking process (not shared)
    private_thoughts = []
    private_thoughts.append("Thinking: Need to identify key research areas")
    private_thoughts.append("Process: Searching academic papers...")
    private_thoughts.append("Process: Found 5 relevant studies")
    private_thoughts.append("Thinking: Synthesizing findings...")
    
    # Generate final result to share
    prompt = f"As a researcher, provide key findings for: {state['task']}. Be concise."
    response = model.invoke([HumanMessage(content=prompt)])
    
    # Only share the final result, not the thinking process
    final_message = AIMessage(
        content=f"[Research Final Result]: {response.content}",
        name="research_agent"
    )
    
    return {
        "shared_messages": [final_message],
        "researcher_scratchpad": private_thoughts  # Keep private thoughts
    }

def analyzer_agent(state: FinalResultsState) -> dict:
    """Analyzer agent with its own private scratchpad"""
    # Private analysis steps (not shared)
    private_analysis = []
    private_analysis.append("Analysis Step 1: Reviewing research results")
    private_analysis.append("Analysis Step 2: Identifying patterns")
    private_analysis.append("Analysis Step 3: Calculating metrics")
    private_analysis.append("Internal Note: Need to focus on key trends")
    
    # Only sees the final results from research, not its thinking
    research_result = next(
        (msg.content for msg in state['shared_messages'] 
         if "Research Final Result" in msg.content),
        "No research available"
    )
    
    # Generate analysis based on final results only
    prompt = f"Analyze this research result: {research_result}"
    response = model.invoke([HumanMessage(content=prompt)])
    
    # Share only final analysis
    final_message = AIMessage(
        content=f"[Analysis Final Result]: {response.content}",
        name="analyzer_agent"
    )
    
    return {
        "shared_messages": [final_message],
        "analyzer_scratchpad": private_analysis  # Keep private
    }

def summary_agent(state: FinalResultsState) -> dict:
    """Summary agent that only sees final results"""
    # Can only see shared final results, not private scratchpads
    shared_results = "\n".join([msg.content for msg in state['shared_messages']])
    
    # Create summary based only on final results
    prompt = f"Create a summary based on these final results:\n{shared_results}"
    response = model.invoke([HumanMessage(content=prompt)])
    
    final_summary = AIMessage(
        content=f"[Summary]: {response.content}",
        name="summary_agent"
    )
    
    # Report on what was visible
    visibility_report = AIMessage(
        content=f"\n[Visibility Report]: This agent only saw {len(state['shared_messages'])} " \
                f"final results. Private scratchpads were hidden.\n" \
                f"Researcher had {len(state.get('researcher_scratchpad', []))} private thoughts.\n" \
                f"Analyzer had {len(state.get('analyzer_scratchpad', []))} private analysis steps.",
        name="system"
    )
    
    return {"shared_messages": [final_summary, visibility_report]}

# Build the graph
def create_final_results_workflow(with_checkpointer=True):
    builder = StateGraph(FinalResultsState)
    
    # Add nodes
    builder.add_node("research", research_agent)
    builder.add_node("analyze", analyzer_agent)
    builder.add_node("summarize", summary_agent)
    
    # Define flow
    builder.add_edge(START, "research")
    builder.add_edge("research", "analyze")
    builder.add_edge("analyze", "summarize")
    builder.add_edge("summarize", END)
    
    # Add checkpointer for LangGraph Studio support
    if with_checkpointer:
        checkpointer = get_checkpointer("memory")
        return builder.compile(checkpointer=checkpointer)
    return builder.compile()

# Example usage
if __name__ == "__main__":
    # Create workflow with checkpointer
    workflow = create_final_results_workflow(with_checkpointer=True)
    
    # Create configuration for state tracking
    config = create_thread_config()
    thread_id = config["configurable"]["thread_id"]
    
    initial_state = {
        "shared_messages": [],
        "researcher_scratchpad": [],
        "analyzer_scratchpad": [],
        "task": "Evaluate the effectiveness of remote work policies"
    }
    
    print("=== Shared Final Results Only Example ===") 
    print("Agents have private scratchpads, only share final results")
    print(f"Thread ID: {thread_id}\n")
    
    # Print studio instructions
    print_studio_instructions("shared_final_results", thread_id)
    
    # Invoke with config
    result = workflow.invoke(initial_state, config)
    
    print("Shared Messages (Final Results Only):")
    print("-" * 50)
    for msg in result["shared_messages"]:
        print(f"{msg.content}\n")
    
    print("\nPrivate Scratchpads (Not Shared Between Agents):")
    print("-" * 50)
    print(f"Researcher's Private Thoughts: {result.get('researcher_scratchpad', [])}")
    print(f"Analyzer's Private Steps: {result.get('analyzer_scratchpad', [])}")
    
    # Show state history for debugging
    print_state_history(workflow, config)
