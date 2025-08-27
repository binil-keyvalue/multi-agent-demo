# LangGraph Studio Visualization Guide

## Overview

All examples in this directory have been enhanced with **LangGraph Studio** support for real-time state visualization and debugging. This allows you to:

- 🎯 **Visualize state flow** between agents
- 📊 **Inspect state changes** at each step
- 🔍 **Debug multi-agent interactions** 
- 📝 **Track message history** and transformations
- ⏰ **Time-travel through execution steps**

## Setup

### 1. Install Dependencies

```bash
pip install langgraph langchain-groq
```

### 2. Set Environment Variables

Create a `.env` file:
```bash
GROQ_API_KEY=your-groq-api-key-here
# Optional: default model
GROQ_MODEL=llama-3.1-8b-instant
```

### 3. Install LangGraph Studio (Optional)

For the full visual experience, install LangGraph Studio:
- Download from: https://studio.langchain.com/
- Or use the web version at: https://smith.langchain.com/

## Running Examples with Visualization

### Method 1: Command Line with State Tracking

Each example now includes state tracking capabilities:

```python
python explicit_control_flow.py
```

Output includes:
- **Thread ID**: Unique identifier for this execution
- **State History**: Step-by-step state changes
- **Studio Instructions**: How to visualize in LangGraph Studio

### Method 2: LangGraph CLI

Test any workflow directly:

```bash
# Test a specific workflow
langgraph test explicit_control_flow

# Run all workflows
langgraph test
```

### Method 3: LangGraph Studio Desktop

1. Open LangGraph Studio
2. Open this directory (`langgraph_examples`)
3. Studio will auto-detect `langgraph.json`
4. Select a graph from the dropdown
5. Click "Run" to execute and visualize

### Method 4: Programmatic with Custom Checkpointing

```python
from studio_utils import get_checkpointer, create_thread_config
from explicit_control_flow import create_explicit_workflow

# Create workflow with SQLite persistence
workflow = create_explicit_workflow(with_checkpointer=True)

# Create config with thread tracking
config = create_thread_config()

# Run with visualization support
result = workflow.invoke(initial_state, config)

# Access state history
for state in workflow.get_state_history(config):
    print(state.values)
```

## Understanding the Visualizations

### State Flow Diagram

```mermaid
graph TD
    Start --> Agent1[Research Agent]
    Agent1 --> Agent2[Analysis Agent]
    Agent2 --> Agent3[Summary Agent]
    Agent3 --> End
    
    style Agent1 fill:#e1f5e1
    style Agent2 fill:#ffe1e1
    style Agent3 fill:#e1e1ff
```

### State Inspector Features

1. **Node Execution**
   - Green: Completed successfully
   - Yellow: Currently executing
   - Red: Error occurred

2. **State Contents**
   - Messages: Full conversation history
   - Private State: Agent-specific data
   - Metadata: Execution details

3. **Timeline View**
   - Scrub through execution steps
   - See state at any point in time
   - Identify bottlenecks or issues

## Configuration File: `langgraph.json`

The configuration file maps Python functions to Studio graphs:

```json
{
  "graphs": {
    "graph_name": "./module.py:function_name"
  }
}
```

## Enhanced Features in Examples

### 1. Explicit Control Flow
- **Visualization**: Linear flow with predetermined edges
- **Key States**: messages, current_task
- **Thread Tracking**: Yes

### 2. Dynamic Control Flow
- **Visualization**: Coordinator node with dynamic routing
- **Key States**: messages, next_agent
- **Thread Tracking**: Yes

### 3. Shared Full History
- **Visualization**: Shows all intermediate thinking steps
- **Key States**: messages (includes all scratchpad entries)
- **Thread Tracking**: Yes

### 4. Shared Final Results
- **Visualization**: Separate private and shared state channels
- **Key States**: shared_messages, *_scratchpad
- **Thread Tracking**: Yes

### 5. Agent-Specific Histories
- **Visualization**: Multiple message channels
- **Key States**: *_agent_messages (per agent)
- **Thread Tracking**: Yes

### 6. Different State Schemas
- **Visualization**: Subgraphs with transformations
- **Key States**: Various per subgraph
- **Thread Tracking**: Yes

### 7. Handoff Representation
- **Visualization**: Different handoff methods
- **Key States**: messages with tool calls/metadata
- **Thread Tracking**: Yes

## Debugging Tips

### 1. State History Analysis

```python
from studio_utils import print_state_history

# After workflow execution
print_state_history(workflow, config, max_steps=10)
```

### 2. Checkpoint Persistence

Use SQLite for persistent state across runs:

```python
from studio_utils import get_checkpointer

checkpointer = get_checkpointer("sqlite")
workflow = builder.compile(checkpointer=checkpointer)
```

### 3. Custom State Inspection

```python
# Get current state
current_state = workflow.get_state(config)
print(f"Current Node: {current_state.next}")
print(f"State Values: {current_state.values}")

# Get specific state snapshot
states = list(workflow.get_state_history(config))
third_state = states[2] if len(states) > 2 else None
```

## Common Issues and Solutions

### Issue: "No state history available"
**Solution**: Ensure checkpointer is enabled:
```python
workflow = create_workflow(with_checkpointer=True)
```

### Issue: "Thread not found in Studio"
**Solution**: Copy the exact thread ID from console output

### Issue: "Graph not appearing in Studio"
**Solution**: Check `langgraph.json` paths are correct

## Advanced Usage

### Custom Checkpointers

```python
from langgraph.checkpoint.postgres import PostgresSaver

# Use PostgreSQL for production
checkpointer = PostgresSaver.from_conn_string(
    "postgresql://user:pass@localhost/db"
)
```

### State Streaming

```python
# Stream state updates in real-time
async for chunk in workflow.astream(initial_state, config):
    print(f"State update: {chunk}")
```

### Parallel Execution Visualization

```python
# See parallel agent execution in Studio
from langgraph.graph import START

builder.add_edge(START, ["agent1", "agent2"])  # Parallel
```

## Best Practices

1. **Always use thread IDs** for tracking specific executions
2. **Add meaningful metadata** to state for better debugging
3. **Use checkpointers** for state persistence and replay
4. **Name your agents clearly** for easy identification in visualizations
5. **Keep state schemas simple** for clearer visualizations

## Resources

- [LangGraph Documentation](https://langchain-ai.github.io/langgraph/)
- [LangGraph Studio](https://studio.langchain.com/)
- [LangSmith Platform](https://smith.langchain.com/)
- [Video Tutorials](https://www.youtube.com/c/LangChain)

## Support

For issues or questions:
- GitHub Issues: https://github.com/langchain-ai/langgraph/issues
- Discord: https://discord.gg/langchain
