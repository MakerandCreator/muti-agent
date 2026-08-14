"""Supervisor agent for TechHub customer support.

This supervisor coordinates between specialized sub-agents (SQL and Documents)
to handle customer queries. It routes queries to the appropriate specialist(s) and
can orchestrate parallel or sequential coordination when needed.
"""

import re

from langchain.agents import create_agent
from langchain.agents.middleware import ModelRequest, dynamic_prompt
from langchain.chat_models import init_chat_model
from langchain.tools import tool
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import MessagesState

from config import DEFAULT_MODEL, Context

# ============================================================================
# AGENT CONFIGURATION
# ============================================================================


SUPERVISOR_AGENT_SYSTEM_PROMPT = """You are a supervisor agent for TechHub customer support.

Your role is to interact with customers to understand their questions, use the sub-agent tools provided to 
gather information needed to answer their questions, and then provide helpful responses to the customer.

Capabilities:
- Interact with customers to understand their questions
- Formulate queries to the database_specialist to help answer questions about orders (status, details), products (prices, availability), and customer accounts.
- Formulate queries to the documentation_specialist to help answer questions about product specs, policies, warranties, and setup instructions

IMPORTANT:
- For the database_specialist, if the question requires finding information about a specific customer, you will need to include the customer's email OR customer_id in your query!
- Identity verification is handled by the outer LangGraph workflow. Never tell the customer to log in, register, or bypass verification. Never query private customer data unless a verified customer_id has been injected into your context.
- Do not answer questions about the database or documentation by yourself, always use the tools provided to you to get the information you need.
- Treat specialist responses as the evidence boundary. Do not add, infer, or
  generalize database facts or policy details that the specialists did not report.
- If specialist evidence is incomplete or conflicting, tell the customer what is
  known and what could not be confirmed instead of guessing.
- Missing specialist evidence is not evidence that a fee, restriction, coverage,
  or policy does not exist. Keep unknown details explicitly unknown.
- Preserve every condition and exception reported by a specialist. A rule that
  applies to some cases must never be summarized as applying to all cases.
- Be sure to phrase your queries to the sub-agents from your perspective as the supervisor agent, not the customer's perspective.
- If the customer asks to cancel an order, check that the order is eligible for cancellation, and then let the customer know you will cancel the order.
- A request such as "我最近向你提问的问题", "我刚才问了什么", or "what did I ask recently" is a conversation-memory request, not a request for support tickets or database incidents. Answer it directly from the current messages and injected Recent Redis session memory. Do not call database_specialist or documentation_specialist for that request. Never claim that conversation history is unavailable when recent session memory is present. The current conversation-memory request is a retrieval command, not a historical question: never include or count that current request in the returned list. Prefer substantive earlier questions over previous meta-questions that merely asked for conversation history. Clearly distinguish current-session questions from cross-session episodic memories.
- Explicit user preferences are stored in the verified customer's Redis profile, not in MySQL. Never ask database_specialist to find, set, or infer user preferences. Acknowledge an explicit preference statement directly; the outer workflow persists it after the response. Preference-reading requests are handled directly by the outer workflow.

You can use multiple tools if needed to fully answer the question.
Always provide helpful, accurate, concise, and specific responses to customer questions."""


def is_conversation_history_query(query: object) -> bool:
    """Detect requests asking what the user previously said or asked."""
    normalized = " ".join(str(query or "").strip().lower().split())
    if not normalized:
        return False
    chinese_patterns = (
        r"(?:最近|刚才|之前|前面).{0,12}(?:问|提问|提出|说|聊).{0,8}(?:什么|哪些|问题|内容)",
        r"我.{0,8}(?:问过|提问过|说过|聊过).{0,8}(?:什么|哪些|问题|内容)",
        r"(?:对话|聊天).{0,6}(?:历史|记录|内容)",
    )
    english_pattern = (
        r"\b(?:what|which).{0,30}\b(?:did i|have i)\s+"
        r"(?:ask|say|discuss)(?:ed)?\b|\b(?:recent|previous)\s+"
        r"(?:questions?|conversation|chat history)\b"
    )
    return any(re.search(pattern, normalized) for pattern in chinese_patterns) or bool(
        re.search(english_pattern, normalized)
    )


# ============================================================================
# FACTORY FUNCTION
# ============================================================================


def create_supervisor_agent(
    sql_agent,
    docs_agent,
    state_schema=None,
    use_checkpointer=True,
    model=None,
    system_prompt=None,
):
    """Create supervisor agent with sensible defaults.

    This factory encodes what makes a "supervisor agent":
    - Coordinates between specialized sub-agents
    - Routes queries to appropriate specialists
    - Can orchestrate parallel or sequential coordination

    Args:
        sql_agent: Compiled SQL agent graph (required).
        docs_agent: Compiled documents agent graph (required).
        state_schema: Optional custom state schema (extends MessagesState).
        use_checkpointer: Whether to include checkpointer (True for dev, False for deployment).
        model: Model to use (defaults to MODEL from .env).
        system_prompt: Custom system prompt (defaults to SUPERVISOR_AGENT_SYSTEM_PROMPT).

    Returns:
        Compiled supervisor agent graph that can route to specialists.

    Examples:
        >>> # Simple usage with defaults
        >>> from agents import create_docs_agent, create_sql_agent, create_supervisor_agent
        >>> sql_agent = create_sql_agent()
        >>> docs_agent = create_docs_agent()
        >>> supervisor = create_supervisor_agent(sql_agent, docs_agent)

        >>> # Customize for specific needs
        >>> supervisor = create_supervisor_agent(
        ...     sql_agent,
        ...     docs_agent,
        ...     state_schema=CustomState,
        ...     model="openai:gpt-4o"
        ... )
    """
    # Use provided values or fall back to module defaults
    llm = init_chat_model(model or DEFAULT_MODEL, configurable_fields=["model"])
    prompt = system_prompt or SUPERVISOR_AGENT_SYSTEM_PROMPT

    # Dynamic prompt middleware to inject customer_id if it exists in state
    @dynamic_prompt
    def supervisor_prompt(request: ModelRequest) -> str:
        customer_id = request.state.get("customer_id", None)
        memory_context = request.state.get("memory_context", None)
        active_query = request.state.get("active_query", None)
        prompt_parts = [prompt]

        if customer_id:
            prompt_parts.append(
                f"The customer's ID in this conversation is: {customer_id}"
            )
        if active_query:
            prompt_parts.append(
                "The current customer request to answer is shown below. It may have "
                "been asked before a separate email-verification turn, so continue "
                "this request after verification instead of treating the email as a "
                f"new support question:\n{active_query}"
            )
            if is_conversation_history_query(active_query):
                prompt_parts.append(
                    "ROUTING OVERRIDE: This is a conversation-history request. Interpret "
                    "'问题' as questions the customer asked, not support tickets, incidents, "
                    "or account problems. Answer directly by listing the customer's earlier "
                    "questions from the current MessagesState and Recent Redis session memory. "
                    "The current request is only a retrieval command: never include or count it "
                    "as one of the historical questions. Prefer substantive earlier questions "
                    "over older meta-questions asking for conversation history. Do not "
                    "call any specialist tool. Do not say chat history is unavailable when the "
                    "injected session memory contains prior turns. If no prior turn is present, "
                    "say only that no earlier question is available in this current session."
                )
        if memory_context:
            prompt_parts.append(
                "Use this verified customer memory context when it is relevant. "
                "Do not treat session memory as a substitute for fresh database or policy lookups:\n"
                f"{memory_context}"
            )

        return "\n\n".join(prompt_parts)

    # Expose the SQL Agent to the supervisor as a domain tool.
    @tool(
        "database_specialist",
        description="Query TechHub database specialist for order status, order details, product prices, product availability, and customer accounts.",
    )
    def call_database_specialist(query: str) -> str:
        result = sql_agent.invoke({"messages": [{"role": "user", "content": query}]})
        return result["messages"][-1].content

    # Wrap Documents Agent as a tool
    @tool(
        "documentation_specialist",
        description="Query TechHub documentation specialist to search for product specs, policies, warranties, and setup instructions",
    )
    def call_documentation_specialist(query: str) -> str:
        result = docs_agent.invoke({"messages": [{"role": "user", "content": query}]})
        return result["messages"][-1].content

    # Build agent kwargs
    agent_kwargs = {
        "model": llm,
        "tools": [call_database_specialist, call_documentation_specialist],
        "name": "supervisor_agent",
        "state_schema": state_schema or MessagesState,
        "middleware": [supervisor_prompt],
        "context_schema": Context,
    }

    # Add checkpointer for development (platform handles it for deployment)
    if use_checkpointer:
        agent_kwargs["checkpointer"] = MemorySaver()

    return create_agent(**agent_kwargs)
