"""
Utility functions for LangGraph Studio integration
Provides checkpointing and visualization support
"""

from langgraph.checkpoint.memory import MemorySaver
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.checkpoint.postgres import PostgresSaver
import uuid
import os
from typing import Optional, Dict, Any
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

def get_checkpointer(checkpoint_type: str = "postgres"):
    """
    Get a checkpointer for state persistence
    
    Args:
        checkpoint_type: "postgres" for PostgreSQL (default), "sqlite" for local file, or "memory" for in-memory
    
    Returns:
        Checkpointer instance
    """
    if checkpoint_type == "postgres":
        # Use PostgreSQL for persistent storage (recommended for production)
        # Get connection string from environment variable
        postgres_url = os.getenv(
            "POSTGRES_URL",
            "postgresql://postgres:postgres@localhost:5432/langgraph"
        )
        try:
            return PostgresSaver.from_conn_string(postgres_url)
        except Exception as e:
            print(f"⚠️  Could not connect to PostgreSQL: {e}")
            print("   Falling back to SQLite checkpointer...")
            checkpoint_type = "sqlite"
    
    if checkpoint_type == "sqlite":
        # Use SQLite for persistent storage across runs
        db_path = os.path.join(os.path.dirname(__file__), ".checkpoints.db")
        return SqliteSaver.from_conn_string(f"sqlite:///{db_path}")
    else:
        # Use in-memory for simple debugging
        return MemorySaver()

def create_thread_config(thread_id: Optional[str] = None) -> Dict[str, Any]:
    """
    Create a configuration with thread_id for state tracking
    
    Args:
        thread_id: Optional thread ID, generates new one if not provided
    
    Returns:
        Configuration dictionary for LangGraph
    """
    if thread_id is None:
        thread_id = str(uuid.uuid4())
    
    return {
        "configurable": {
            "thread_id": thread_id
        }
    }

def print_state_history(workflow, config, max_steps: int = 10):
    """
    Print the state history for debugging
    
    Args:
        workflow: Compiled LangGraph workflow
        config: Configuration with thread_id
        max_steps: Maximum number of steps to display
    """
    print("\n📊 State History (LangGraph Studio Compatible):")
    print("-" * 60)
    
    try:
        states = list(workflow.get_state_history(config))
        
        # Reverse to show chronological order
        states = states[::-1][:max_steps]
        
        for i, state in enumerate(states, 1):
            print(f"\n🔸 Step {i}:")
            
            # Show metadata
            metadata = state.metadata or {}
            if metadata:
                print(f"   Metadata: {metadata}")
            
            # Show state values
            if hasattr(state, 'values'):
                for key, value in state.values.items():
                    if key == "messages":
                        print(f"   Messages: {len(value)} message(s)")
                        if value and len(value) <= 3:
                            for msg in value:
                                print(f"      - {msg.content[:100]}...")
                    else:
                        print(f"   {key}: {str(value)[:100]}...")
            
            # Show next node
            if hasattr(state, 'next'):
                print(f"   Next: {state.next}")
    except Exception as e:
        print(f"   Unable to retrieve state history: {e}")
        print("   (This is normal if no checkpointer is configured)")

def visualize_graph(workflow, output_path: str = "graph.png"):
    """
    Export graph visualization for viewing
    
    Args:
        workflow: Compiled LangGraph workflow
        output_path: Path to save the visualization
    """
    try:
        from IPython.display import Image, display
        import matplotlib.pyplot as plt
        
        # Get the graph structure
        graph_image = workflow.get_graph().draw_mermaid_png()
        
        # Save to file
        with open(output_path, "wb") as f:
            f.write(graph_image)
        
        print(f"✅ Graph visualization saved to: {output_path}")
        
        # Try to display if in Jupyter environment
        try:
            display(Image(graph_image))
        except:
            pass
            
    except ImportError:
        print("ℹ️  Install 'matplotlib' and 'IPython' for graph visualization")
    except Exception as e:
        print(f"⚠️  Could not generate visualization: {e}")

def print_studio_instructions(graph_name: str, thread_id: str):
    """
    Print instructions for using LangGraph Studio
    
    Args:
        graph_name: Name of the graph as defined in langgraph.json
        thread_id: Thread ID for the current execution
    """
    print("\n" + "="*60)
    print("🎨 LangGraph Studio Integration")
    print("="*60)
    print(f"\n📌 Graph: {graph_name}")
    print(f"🔗 Thread ID: {thread_id}")
    print("\nTo visualize in LangGraph Studio:")
    print("1. Install LangGraph Studio from: https://studio.langchain.com/")
    print("2. Open this directory in LangGraph Studio")
    print("3. Select the graph from the dropdown")
    print(f"4. Use Thread ID: {thread_id} to inspect this execution")
    print("\nAlternatively, run with the LangGraph CLI:")
    print(f"   langgraph test {graph_name}")
    print("\n💾 State Persistence: Using PostgreSQL checkpointer")
    print("   Configure with POSTGRES_URL environment variable")
    print("="*60 + "\n")
