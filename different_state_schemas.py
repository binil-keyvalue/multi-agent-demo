"""
Example 6: Different State Schemas for Subagents
Agents with different state requirements using subgraphs and transformations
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

# Main graph state - general purpose
class MainState(TypedDict):
    messages: Annotated[Sequence[BaseMessage], add_messages]
    task: str
    final_output: str

# Search agent state - specialized for search
class SearchAgentState(TypedDict):
    query: str
    search_results: List[str]
    relevance_scores: List[float]
    
# Data processor state - specialized for data operations  
class DataProcessorState(TypedDict):
    raw_data: List[str]
    processed_data: dict
    validation_errors: List[str]
    metrics: dict

# Writer agent state - specialized for content creation
class WriterAgentState(TypedDict):
    content_pieces: List[str]
    tone: str
    word_count: int
    formatted_output: str

# Initialize the model
model = ChatGroq(model=os.getenv("GROQ_MODEL", "llama-3.1-8b-instant"), temperature=0.7)

def main_coordinator(state: MainState) -> dict:
    """Main coordinator that works with the general state"""
    initial_message = AIMessage(
        content=f"[Coordinator]: Starting task: {state['task']}",
        name="coordinator"
    )
    return {"messages": [initial_message]}

def search_agent_subgraph():
    """Subgraph for search agent with its own state schema"""
    builder = StateGraph(SearchAgentState)
    
    def search_node(state: SearchAgentState) -> dict:
        # Simulate search with specialized state
        results = [
            f"Result 1 for '{state['query']}'",
            f"Result 2 for '{state['query']}'",
            f"Result 3 for '{state['query']}'"
        ]
        scores = [0.95, 0.87, 0.76]
        
        return {
            "search_results": results,
            "relevance_scores": scores
        }
    
    builder.add_node("search", search_node)
    builder.add_edge(START, "search")
    builder.add_edge("search", END)
    
    return builder.compile()

def data_processor_subgraph():
    """Subgraph for data processor with different state needs"""
    builder = StateGraph(DataProcessorState)
    
    def process_node(state: DataProcessorState) -> dict:
        # Process data with specialized state
        processed = {
            "total_items": len(state.get('raw_data', [])),
            "processed_items": len(state.get('raw_data', [])),
            "status": "completed"
        }
        
        metrics = {
            "processing_time": "0.5s",
            "memory_used": "12MB",
            "efficiency": 0.92
        }
        
        return {
            "processed_data": processed,
            "metrics": metrics,
            "validation_errors": []
        }
    
    builder.add_node("process", process_node)
    builder.add_edge(START, "process")
    builder.add_edge("process", END)
    
    return builder.compile()

def writer_agent_subgraph():
    """Subgraph for writer with content-specific state"""
    builder = StateGraph(WriterAgentState)
    
    def write_node(state: WriterAgentState) -> dict:
        # Generate content with specialized state
        content = " ".join(state.get('content_pieces', []))
        
        formatted = f"""
        [Writer Output - {state.get('tone', 'professional')} tone]
        Word Count Target: {state.get('word_count', 100)}
        
        {content if content else 'Generated content based on inputs...'}
        """
        
        return {"formatted_output": formatted}
    
    builder.add_node("write", write_node)
    builder.add_edge(START, "write")
    builder.add_edge("write", END)
    
    return builder.compile()

# Transform functions to bridge between different state schemas
def transform_main_to_search(main_state: MainState) -> SearchAgentState:
    """Transform main state to search agent state"""
    return {
        "query": main_state.get('task', ''),
        "search_results": [],
        "relevance_scores": []
    }

def transform_search_to_main(search_state: SearchAgentState) -> dict:
    """Transform search results back to main state"""
    results_summary = f"Found {len(search_state['search_results'])} results"
    message = AIMessage(
        content=f"[Search Agent]: {results_summary}. Top result: {search_state['search_results'][0] if search_state['search_results'] else 'None'}",
        name="search"
    )
    return {"messages": [message]}

def transform_main_to_data(main_state: MainState) -> DataProcessorState:
    """Transform main state to data processor state"""
    # Extract any data references from messages
    raw_data = []
    for msg in main_state.get('messages', []):
        if "Result" in msg.content:
            raw_data.append(msg.content)
    
    return {
        "raw_data": raw_data,
        "processed_data": {},
        "validation_errors": [],
        "metrics": {}
    }

def transform_data_to_main(data_state: DataProcessorState) -> dict:
    """Transform data processor results back to main state"""
    metrics_summary = f"Processed {data_state['processed_data'].get('total_items', 0)} items"
    message = AIMessage(
        content=f"[Data Processor]: {metrics_summary}. Efficiency: {data_state['metrics'].get('efficiency', 0)}",
        name="data_processor"
    )
    return {"messages": [message]}

def transform_main_to_writer(main_state: MainState) -> WriterAgentState:
    """Transform main state to writer state"""
    # Collect content pieces from messages
    content_pieces = [msg.content for msg in main_state.get('messages', [])]
    
    return {
        "content_pieces": content_pieces,
        "tone": "professional",
        "word_count": 150,
        "formatted_output": ""
    }

def transform_writer_to_main(writer_state: WriterAgentState) -> dict:
    """Transform writer output back to main state"""
    return {
        "messages": [AIMessage(content=writer_state['formatted_output'], name="writer")],
        "final_output": writer_state['formatted_output']
    }

# Build the main graph that coordinates subgraphs
def create_different_schemas_workflow():
    builder = StateGraph(MainState)
    
    # Create subgraphs
    search_subgraph = search_agent_subgraph()
    data_subgraph = data_processor_subgraph()
    writer_subgraph = writer_agent_subgraph()
    
    # Add main coordinator
    builder.add_node("coordinator", main_coordinator)
    
    # Add subgraph nodes with transformations
    def search_with_transform(state: MainState) -> dict:
        search_input = transform_main_to_search(state)
        search_result = search_subgraph.invoke(search_input)
        return transform_search_to_main(search_result)
    
    def data_with_transform(state: MainState) -> dict:
        data_input = transform_main_to_data(state)
        data_result = data_subgraph.invoke(data_input)
        return transform_data_to_main(data_result)
    
    def writer_with_transform(state: MainState) -> dict:
        writer_input = transform_main_to_writer(state)
        writer_result = writer_subgraph.invoke(writer_input)
        return transform_writer_to_main(writer_result)
    
    builder.add_node("search", search_with_transform)
    builder.add_node("data", data_with_transform)
    builder.add_node("writer", writer_with_transform)
    
    # Define flow
    builder.add_edge(START, "coordinator")
    builder.add_edge("coordinator", "search")
    builder.add_edge("search", "data")
    builder.add_edge("data", "writer")
    builder.add_edge("writer", END)
    
    return builder.compile()

# Example usage
if __name__ == "__main__":
    workflow = create_different_schemas_workflow()
    
    initial_state = {
        "messages": [],
        "task": "Research and summarize best practices for API design",
        "final_output": ""
    }
    
    print("=== Different State Schemas Example ===\n")
    print("Each agent/subgraph has its own specialized state schema\n")
    print("State Schemas:")
    print("- Main: messages, task, final_output")
    print("- Search: query, search_results, relevance_scores")
    print("- Data: raw_data, processed_data, metrics, validation_errors")
    print("- Writer: content_pieces, tone, word_count, formatted_output\n")
    
    result = workflow.invoke(initial_state)
    
    print("Execution Flow with Transformations:")
    print("-" * 50)
    for msg in result["messages"]:
        print(f"{msg.content}\n")
    
    if result.get("final_output"):
        print("Final Output:")
        print("-" * 50)
        print(result["final_output"])
