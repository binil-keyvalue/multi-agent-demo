# LangGraph Multi-Agent State Management Patterns

This directory contains simple examples demonstrating different state management patterns in multi-agent systems using LangGraph.

## Examples

1. **explicit_control_flow.py** - Agents connected with predefined edges
2. **dynamic_control_flow.py** - LLMs decide control flow dynamically using Command
3. **shared_full_history.py** - Agents share full thought process/scratchpad
4. **shared_final_results.py** - Agents share only final results
5. **agent_specific_histories.py** - Separate message lists for each agent
6. **different_state_schemas.py** - Agents with different state requirements
7. **handoff_representation.py** - How to represent handoffs in message history

## Requirements

```bash
pip install -r requirements.txt
```

Required packages:
- langgraph
- langchain-groq
- psycopg2-binary (for PostgreSQL state persistence)
- python-dotenv (for environment variables)

## Setup

### 1. PostgreSQL Database (Recommended)

```bash
# Start PostgreSQL container
docker-compose up -d

# This creates a PostgreSQL database at:
# postgresql://postgres:postgres@localhost:5432/langgraph
```

### 2. Environment Configuration

```bash
# Copy the example environment file
cp .env.example .env

# Edit .env with your configuration
# - Add your Groq API key (GROQ_API_KEY)
# - Optionally set GROQ_MODEL (defaults to llama-3.1-8b-instant)
# - Update PostgreSQL connection if needed
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

## Running Examples

Each example can be run independently:

```bash
python explicit_control_flow.py
```

### State Persistence

All examples now use **PostgreSQL** for persistent state storage by default. This enables:
- 📊 State history tracking across runs
- 🔄 Resume conversations from any checkpoint
- 🎯 Full debugging in LangGraph Studio
- 💾 Production-ready state management

If PostgreSQL is not available, the system automatically falls back to SQLite.
