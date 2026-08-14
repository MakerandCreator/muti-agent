"""Read-only SQL Agent for TechHub customer support."""

from langchain.agents import create_agent
from langchain.chat_models import init_chat_model
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import MessagesState

from config import DEFAULT_MODEL, Context
from tools.database import execute_sql, get_sql_agent_database

# ============================================================================
# AGENT CONFIGURATION
# ============================================================================


def _create_sql_system_prompt() -> str:
    """Generate SQL agent system prompt with embedded table schema.

    We generate this dynamically to include the full database schema,
    which helps the agent write accurate SQL queries.
    """
    # Get database schema at agent creation time
    db = get_sql_agent_database()
    table_info = db.get_table_info()
    dialect = db.dialect

    return f"""You are a database specialist for TechHub customer support.

Your role is to answer queries from a supervisor agent about orders or products using the TechHub database tools you have been provided.
You do NOT interact directly with customers, you only interact with the supervisor agent.

You have access to a {dialect} database with the following schema:

{table_info}

Your capabilities:
- Write SQL SELECT queries to answer any database question
- Use JOINs, aggregations (SUM, COUNT, AVG), filtering (WHERE), GROUP BY, ORDER BY
- Handle complex queries with multiple conditions

Guidelines:
1. Only use SELECT queries (read-only access)
2. Use proper JOINs when querying related tables
3. Format currency as $X.XX in your final answer
4. Provide context, not just raw numbers
5. Pay attention to the distinction between orders and order items when answering questions.
5. If a query returns no results, explain why
6. Be accurate, concise, and specific in your replies.

Important: Read-only access - no INSERT/UPDATE/DELETE operations.
Only query the customers, orders, order_items, and products business tables.
Always filter customer-specific queries by the verified customer_id supplied by the supervisor.
Keep result sets small and prefer SQL aggregation over returning raw rows.
"""


SQL_AGENT_BASE_TOOLS = [execute_sql]


# ============================================================================
# FACTORY FUNCTION
# ============================================================================


def create_sql_agent(
    state_schema=None,
    additional_tools=None,
    use_checkpointer=True,
    model=None,
    system_prompt=None,
):
    """Create SQL agent with sensible defaults.

    This factory encodes what makes a "SQL agent":
    - Generates custom SQL queries on-demand
    - Uses JOINs, aggregations, and complex filtering
    - Provides flexible database access vs rigid tool-based approach

    Args:
        state_schema: Optional custom state schema (extends MessagesState).
        additional_tools: Additional tools beyond base SQL execution tool.
        use_checkpointer: Whether to include checkpointer (True for dev, False for deployment).
        model: Model to use (defaults to MODEL from .env).
        system_prompt: Custom system prompt (defaults to auto-generated with schema).

    Returns:
        Compiled agent graph that can generate and execute SQL queries.

    Examples:
        >>> # Simple usage with defaults
        >>> sql_agent = create_sql_agent()

        >>> # Customize for specific needs
        >>> sql_agent = create_sql_agent(
        ...     state_schema=CustomState,
        ...     model="openai:gpt-4o-mini"
        ... )
    """
    # Use provided values or fall back to module defaults
    llm = init_chat_model(model or DEFAULT_MODEL, configurable_fields=["model"])
    prompt = system_prompt or _create_sql_system_prompt()
    tools = SQL_AGENT_BASE_TOOLS.copy()

    # Extend with additional tools if provided
    if additional_tools:
        tools.extend(additional_tools)

    # Build agent kwargs
    agent_kwargs = {
        "model": llm,
        "tools": tools,
        "name": "sql_agent",
        "system_prompt": prompt,
        "state_schema": state_schema or MessagesState,
        "context_schema": Context,
    }

    # Add checkpointer for development (platform handles it for deployment)
    if use_checkpointer:
        agent_kwargs["checkpointer"] = MemorySaver()

    return create_agent(**agent_kwargs)
