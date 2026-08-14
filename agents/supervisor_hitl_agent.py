"""LangGraph supervisor with identity-verification HITL and memory."""

import logging
import re
from typing import Literal, NamedTuple

from langchain.chat_models import init_chat_model
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.types import Command, interrupt
from langgraph.runtime import Runtime
from typing_extensions import Annotated, TypedDict

from agents.supervisor_agent import (
    create_supervisor_agent,
    is_conversation_history_query,
)
from config import DEFAULT_MODEL, Context
from tools.database import find_customer_by_email
from tools.long_term_memory import (
    LongTermMemory,
    load_long_term_memory,
    save_episodic_memory_chunk,
)
from tools.memory import (
    content_to_text,
    load_recent_customer_conversation_memory,
    load_recent_customer_questions,
    save_conversation_memory,
)
from tools.preferences import (
    UserPreference,
    create_user_preference,
    load_user_preference_context,
    load_user_preferences,
    save_user_preferences,
)
from config import DEFAULT_LONG_TERM_MEMORY_ENABLED


logger = logging.getLogger(__name__)
LONG_TERM_MEMORY_TRIGGERS = (
    "remember",
    "keep in mind",
    "from now on",
    "i prefer",
    "my preference",
    "请记住",
    "记住我",
    "请记住这个偏好",
    "以后都",
    "以后所有",
    "从现在起",
    "默认使用",
    "我偏好",
    "我喜欢",
    "我不喜欢",
)

# ============================================================================
# CUSTOM STATE SCHEMA
# ============================================================================


class IntermediateState(MessagesState):
    """Intermediate MessagesState with customer_id for verification tracking.

    MessagesState includes a `messages` key with proper reducers by default.
    Shared keys automatically flow between parent and subgraphs.
    """

    customer_id: str
    active_query: str
    memory_context: str
    recent_questions: list[str]
    intent: str
    requires_verification: bool


# ============================================================================
# HELPER SCHEMAS AND FUNCTIONS
# ============================================================================


class QueryClassification(TypedDict):
    """Classification of whether customer identity verification is required."""

    reasoning: Annotated[
        str, ..., "Brief explanation of why verification is or isn't needed"
    ]
    requires_verification: Annotated[
        bool,
        ...,
        "True if the query requires knowing customer identity (e.g., 'my orders', 'my account', 'my purchases'). False for general questions (product info, policies, how-to questions).",
    ]
    intent: Annotated[
        Literal[
            "personal_data",
            "structured_data",
            "documentation",
            "mixed",
            "general",
        ],
        ...,
        "Primary query intent used for observability and downstream routing context.",
    ]


class EmailExtraction(TypedDict):
    """Schema for extracting email from user message."""

    email: Annotated[
        str,
        ...,
        "The email address extracted from the message, or empty string if none found",
    ]


class LongTermMemoryExtraction(TypedDict):
    """Stable customer facts worth retaining beyond the current session."""

    memories: list[LongTermMemory]


class ResolvedPreference(TypedDict):
    """One normalized new preference after conflict resolution."""

    subject: str
    content: str


class PreferenceResolution(TypedDict):
    """Model decision for retaining old preferences and adding current ones."""

    keep_existing_ids: list[str]
    new_preferences: list[ResolvedPreference]


class CustomerInfo(NamedTuple):
    """Customer information returned from validation."""

    customer_id: str
    customer_name: str


def is_sensitive_customer_query(query: str) -> bool:
    """Detect clear private-data requests before asking the classifier model.

    Identity checks are a security boundary, so obvious cases must not depend on
    probabilistic model classification. The LLM still handles ambiguous intent.
    """
    normalized = " ".join(str(query).strip().lower().split())
    if not normalized:
        return False

    # Cross-session conversation history is private customer data and must use
    # the same verified customer_id boundary as orders and account records.
    if is_conversation_history_query(normalized):
        return True

    # Preferences belong to a verified customer profile in Redis. Both reading
    # and writing that profile require a customer_id, including in a new thread.
    if (
        is_user_preference_query(normalized)
        or should_extract_long_term_memory(normalized)
        or extract_explicit_preference_memories(normalized)
    ):
        return True

    if re.search(r"\bord[-_]?\d[\w-]*\b", normalized, flags=re.IGNORECASE):
        return True

    chinese_personal_markers = (
        "我的",
        "我最近",
        "我所有",
        "我买",
        "我购买",
        "我花",
        "我消费",
        "本人",
        "帮我查",
        "给我查",
    )
    chinese_sensitive_terms = (
        "订单",
        "购买记录",
        "消费记录",
        "消费金额",
        "账户",
        "账号",
        "退款记录",
        "退货状态",
        "收货地址",
        "物流信息",
        "花了多少钱",
        "最贵商品",
    )
    if any(marker in normalized for marker in chinese_personal_markers) and any(
        term in normalized for term in chinese_sensitive_terms
    ):
        return True
    if re.search(
        r"(?:我|本人).{0,30}(?:花了多少钱|消费了多少|买过什么|购买了什么|最贵(?:的)?商品)",
        normalized,
    ):
        return True

    english_personal = re.search(
        r"\b(my|mine|i\s+(?:bought|ordered|purchased|spent))\b", normalized
    )
    english_sensitive = re.search(
        r"\b(order|orders|account|purchases?|purchase history|spending|"
        r"refund status|return status|shipping address|tracking)\b",
        normalized,
    )
    return bool(english_personal and english_sensitive)


def classify_query_intent(query: str, model: str = DEFAULT_MODEL) -> QueryClassification:
    """Classify whether a query requires customer identity verification.

    Args:
        query: The user's query string
        model: Model to use for classification (defaults to DEFAULT_MODEL)

    Returns:
        QueryClassification dict with reasoning and requires_verification fields
    """
    llm = init_chat_model(model, configurable_fields=["model"])
    structured_llm = llm.with_structured_output(QueryClassification)
    classification_prompt = """Classify whether the user's request requires private customer data.

Return requires_verification=true for personal orders, purchase history, spending,
account details, addresses, refunds, returns, or any request tied to a specific
customer. This includes Chinese requests such as '查询我的订单' and English requests
such as 'show my orders'. Return false only for public product information, policies,
warranties, and general how-to questions. When uncertain, require verification.
This step only classifies and routes; never tell the user to log in."""

    classification = structured_llm.invoke(
        [
            {"role": "system", "content": classification_prompt},
            {"role": "user", "content": query},
        ]
    )

    return classification


def create_email_extractor(model: str = DEFAULT_MODEL):
    """Create an LLM configured to extract emails from natural language.

    Args:
        model: Model to use for email extraction (defaults to DEFAULT_MODEL)
    """
    llm = init_chat_model(model, configurable_fields=["model"])
    return llm.with_structured_output(EmailExtraction)


def extract_long_term_memories(
    query: object,
    response: object,
    model: str = DEFAULT_MODEL,
) -> list[LongTermMemory]:
    """Extract only explicit user preferences from one completed turn."""
    query_text = content_to_text(query).strip()
    response_text = content_to_text(response).strip()
    explicit_preferences = extract_explicit_preference_memories(query_text)
    if explicit_preferences:
        return explicit_preferences

    llm = init_chat_model(model, configurable_fields=["model"])
    structured_llm = llm.with_structured_output(LongTermMemoryExtraction)
    result = structured_llm.invoke(
        [
            {
                "role": "system",
                "content": (
                    "Extract explicit user preferences from the completed support turn. "
                    "Keep only preferences the customer clearly asks the system to remember, "
                    "such as preferred language, response style, programming language, brands, "
                    "or likes and dislikes. Never store credentials, email addresses, payment "
                    "details, authentication data, raw database rows, or speculative facts. "
                    "Use memory_type preference. Return an empty memories list when no explicit "
                    "preference is present. Use a semantic subject such as response programming "
                    "language so conflicting values can be recognized later."
                ),
            },
            {
                "role": "user",
                "content": f"Customer query:\n{query_text}\n\nAgent response:\n{response_text}",
            },
        ]
    )
    return result.get("memories", [])


def resolve_preference_conflicts(
    *,
    existing_preferences: list[UserPreference],
    extracted_preferences: list[LongTermMemory],
    session_id: str,
    model: str = DEFAULT_MODEL,
) -> list[UserPreference]:
    """Use the model to let newer explicit preferences replace semantic conflicts."""
    if not extracted_preferences:
        return existing_preferences

    llm = init_chat_model(model, configurable_fields=["model"])
    resolver = llm.with_structured_output(PreferenceResolution)
    result = resolver.invoke(
        [
            {
                "role": "system",
                "content": (
                    "Resolve a user's explicit preference profile. New preferences are the "
                    "latest statements and must replace older preferences that conflict on the "
                    "same semantic topic. For example, 'always answer using Java' conflicts "
                    "with the newer 'always answer using Python'; keep only Python. Preserve "
                    "unrelated existing preferences. Return keep_existing_ids containing only "
                    "non-conflicting existing records, and new_preferences containing concise, "
                    "normalized versions of the latest preferences. Never invent preferences "
                    "or include sensitive data."
                ),
            },
            {
                "role": "user",
                "content": (
                    "Existing preferences (oldest to newest):\n"
                    f"{existing_preferences or '(none)'}\n\n"
                    "Latest explicitly stated preferences:\n"
                    f"{extracted_preferences}"
                ),
            },
        ]
    )
    existing_by_id = {
        preference["preference_id"]: preference for preference in existing_preferences
    }
    keep_ids = {
        str(value) for value in result.get("keep_existing_ids", [])
    }
    new_values = result.get("new_preferences", [])
    if not new_values:
        logger.warning(
            "Preference conflict resolver returned no latest preferences; "
            "preserving the existing profile"
        )
        return existing_preferences
    resolved = [
        preference
        for preference_id, preference in existing_by_id.items()
        if preference_id in keep_ids
    ]
    for value in new_values:
        preference = create_user_preference(
            subject=value.get("subject", ""),
            content=value.get("content", ""),
            session_id=session_id,
        )
        if preference:
            resolved.append(preference)
    return resolved


def compress_episodic_memory_context(
    *,
    query: object,
    episodic_memory: str,
    model: str = DEFAULT_MODEL,
) -> str:
    """Deduplicate recalled Qdrant history before prompt injection."""
    query_text = content_to_text(query).strip()
    if not query_text or not episodic_memory:
        return ""
    llm = init_chat_model(model, configurable_fields=["model"])
    result = llm.invoke(
        [
            {
                "role": "system",
                "content": (
                    "Deduplicate recalled episodic customer-support memories before they enter "
                    "the prompt. This is deduplication-first light compression, not aggressive "
                    "summarization. Merge only repeated statements of the same fact, decision, "
                    "outcome, or unresolved task. Preserve distinct events, dates, identifiers, "
                    "results, and useful details even when they are only indirectly related to "
                    "the current request. Every distinct case ID and order ID must appear at "
                    "least once; never collapse identifier lists into ranges. If two records "
                    "conflict on the same fact, retain the "
                    "newest timestamp and discard the older version. Remove greetings, repeated "
                    "tool narration, and duplicate raw rows. Explicit user preferences are "
                    "supplied through a separate Redis profile, so omit preferences here. Do "
                    "not invent, generalize, or blur facts. Return only the deduplicated memory "
                    "context, or an empty string only when every recalled item is unusable."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Current request:\n{query_text}\n\n"
                    f"Recalled episodic memory to deduplicate:\n{episodic_memory}"
                ),
            },
        ]
    )
    return content_to_text(result.content).strip()


def extract_explicit_preference_memories(query: object) -> list[LongTermMemory]:
    """Deterministically retain explicit preferences if model extraction is empty."""
    text = " ".join(content_to_text(query).strip().split())
    if not text:
        return []

    programming_rule = re.search(
        r"(?:我改变主意了[，,]?\s*)?(?:以后|从现在起)(?:都|所有)?"
        r"(?P<topic>[^。；;]{0,60}?)(?:都|默认)?(?:使用|用)\s*"
        r"(?P<language>Java|Python|JavaScript|TypeScript|"
        r"C\+\+|Go|Golang|Rust|C#)",
        text,
        flags=re.IGNORECASE,
    )
    if programming_rule and re.search(
        r"编程|代码|示例|回答", programming_rule.group("topic")
    ):
        language = programming_rule.group("language")
        normalized_language = {
            "java": "Java",
            "python": "Python",
            "javascript": "JavaScript",
            "typescript": "TypeScript",
            "golang": "Go",
            "go": "Go",
            "rust": "Rust",
            "c++": "C++",
            "c#": "C#",
        }.get(language.casefold(), language)
        return [
            {
                "memory_type": "preference",
                "subject": "编程回答语言",
                "content": f"用户要求以后所有编程示例使用{normalized_language}回答。",
            }
        ]

    chinese_match = re.search(
        r"我(?:更)?(?P<kind>喜欢|偏好|不喜欢)(?P<body>.+)",
        text,
        flags=re.IGNORECASE,
    )
    if chinese_match:
        preference_kind = chinese_match.group("kind")
        body = re.split(
            r"(?:，|,|；|;)?(?:请)?(?:记住|牢记|保存).*$|"
            r"(?:，|,)?并(?:查询|推荐|告诉|帮).*$",
            chinese_match.group("body"),
            maxsplit=1,
        )[0].strip(" ，,。.;；")
        memories: list[LongTermMemory] = []
        for part in re.split(r"[，,；;、]|(?:\s+和\s+)", body):
            part = part.strip(" ，,。.;；")
            if not part:
                continue
            topic_match = re.search(
                r"(鼠标|键盘|笔记本(?:电脑)?|显示器|耳机|回答(?:方式)?|语言)",
                part,
            )
            subject = (
                f"{topic_match.group(1)}偏好"
                if topic_match
                else f"明确偏好-{len(memories) + 1}"
            )
            verb = "不喜欢" if preference_kind == "不喜欢" else "偏好"
            memories.append(
                {
                    "memory_type": "preference",
                    "subject": subject,
                    "content": f"用户明确表示{verb}{part}。",
                }
            )
        return memories

    english_match = re.search(
        r"\bi\s+(?P<kind>prefer|like|dislike)\s+(?P<body>.+)",
        text,
        flags=re.IGNORECASE,
    )
    if not english_match:
        return []
    body = re.split(
        r"\b(?:please\s+)?remember\b|\band\s+(?:show|find|recommend|tell)\b",
        english_match.group("body"),
        maxsplit=1,
        flags=re.IGNORECASE,
    )[0].strip(" ,.;")
    if not body:
        return []
    kind = english_match.group("kind").lower()
    verb = "dislikes" if kind == "dislike" else "prefers"
    return [
        {
            "memory_type": "preference",
            "subject": "explicit preference",
            "content": f"Customer explicitly {verb} {body}.",
        }
    ]


def should_extract_long_term_memory(query: object) -> bool:
    """Avoid an extra LLM call unless the customer explicitly states a durable fact."""
    normalized = content_to_text(query).lower()
    return any(trigger in normalized for trigger in LONG_TERM_MEMORY_TRIGGERS)


def is_user_preference_query(query: object) -> bool:
    """Detect requests that ask to read the verified customer's preferences."""
    normalized = " ".join(content_to_text(query).strip().lower().split())
    if not normalized:
        return False

    chinese_patterns = (
        r"我的偏好(?:是|有)?(?:什么|哪些)",
        r"(?:你|系统)(?:还)?(?:记得|知道|保存了)我的偏好",
        r"(?:查询|查看|读取|告诉我)(?:一下)?我的偏好",
        r"我(?:之前|以前)设置了什么偏好",
    )
    english_patterns = (
        r"\bwhat (?:are|were) my preferences\b",
        r"\bdo you (?:still )?(?:remember|know) my preferences?\b",
        r"\b(?:show|list|read|tell me) my preferences?\b",
        r"\bwhat preferences? (?:do you have|are stored) for me\b",
    )
    return any(re.search(pattern, normalized) for pattern in chinese_patterns) or any(
        re.search(pattern, normalized) for pattern in english_patterns
    )


def archive_session_memory_chunk(
    *,
    customer_id: str,
    session_id: str,
    archived_items: list[dict],
    model: str = DEFAULT_MODEL,
) -> bool:
    """Summarize older Redis turns as one independently retrievable memory chunk."""
    if not customer_id or not session_id or not archived_items:
        return False

    transcript_lines = []
    for item in archived_items:
        transcript_lines.append(
            f"User: {content_to_text(item.get('user_message', '')).strip()}"
        )
        transcript_lines.append(
            f"Agent: {content_to_text(item.get('agent_response', '')).strip()}"
        )
    transcript = "\n".join(transcript_lines)

    llm = init_chat_model(model, configurable_fields=["model"])
    result = llm.invoke(
        [
            {
                "role": "system",
                "content": (
                    "Summarize this archived customer-support conversation chunk. Preserve only "
                    "useful customer goals, confirmed outcomes, key "
                    "decisions, and unresolved follow-ups. Remove greetings, repetition, tool "
                    "narration, raw database rows, and transient wording. Treat every distinct "
                    "case ID and order ID as a separate useful fact and include each identifier "
                    "at least once, even when several cases have the same outcome. Never include email "
                    "addresses, phone numbers, delivery addresses, credentials, authentication "
                    "data, payment details, or explicit user preferences because preferences "
                    "are stored separately in Redis. Do not invent facts. Keep the result concise "
                    "and use the conversation's primary language. Return only the summary."
                ),
            },
            {
                "role": "user",
                "content": f"Archived turns:\n{transcript}",
            },
        ]
    )
    summary = content_to_text(result.content).strip()
    normalized_summary = summary.casefold()
    if not summary or any(
        marker in normalized_summary
        for marker in (
            "no usable information",
            "nothing to summarize",
            "no information to summarize",
            "无可用信息",
            "没有可总结",
        )
    ):
        return False
    return save_episodic_memory_chunk(
        customer_id=customer_id,
        session_id=session_id,
        archived_items=archived_items,
        summary=summary,
    )


def validate_customer_email(email: str) -> CustomerInfo | None:
    """Validate email format and lookup customer in database.

    Args:
        email: Email address to validate
    Returns:
        CustomerInfo with customer_id and customer_name if valid, None otherwise
    """
    # Check email format
    if not email or "@" not in email:
        return None

    result = find_customer_by_email(email)
    if result is None:
        return None
    customer_id, customer_name = result
    return CustomerInfo(customer_id=customer_id, customer_name=customer_name)


# ============================================================================
# GRAPH NODES
# ============================================================================


def get_session_id(config: RunnableConfig | None) -> str:
    """Resolve session id from LangGraph's configurable thread_id."""
    if not config:
        return "default-session"
    configurable = config.get("configurable", {})
    return str(
        configurable.get("thread_id")
        or configurable.get("session_id")
        or "default-session"
    )


def load_memory(
    state: IntermediateState,
    config: RunnableConfig,
    runtime: Runtime[Context],
) -> dict:
    """Load persisted memory for the verified customer/session."""
    customer_id = state.get("customer_id")
    memory_context = ""
    active_query = state.get("active_query", "")

    if customer_id:
        model = runtime.context.model if runtime.context is not None else DEFAULT_MODEL
        session_id = get_session_id(config)
        if is_user_preference_query(active_query):
            return {
                "memory_context": load_user_preference_context(
                    customer_id=customer_id
                )
            }
        if is_conversation_history_query(active_query):
            recent_questions = load_recent_customer_questions(
                customer_id=customer_id,
                current_session_id=session_id,
                exclude_user_message=active_query,
            )
            return {
                "memory_context": "",
                "recent_questions": [
                    question
                    for question in recent_questions
                    if not is_conversation_history_query(question)
                ],
            }

        session_memory = load_recent_customer_conversation_memory(
            customer_id=customer_id,
            current_session_id=session_id,
            exclude_user_message=active_query,
        )
        preference_memory = load_user_preference_context(customer_id=customer_id)
        recalled_episodic_memory = load_long_term_memory(
            customer_id=customer_id,
            query=active_query,
        )
        episodic_memory = (
            compress_episodic_memory_context(
                query=active_query,
                episodic_memory=recalled_episodic_memory,
                model=model,
            )
            if recalled_episodic_memory
            else ""
        )
        memory_context = "\n\n".join(
            value
            for value in (session_memory, preference_memory, episodic_memory)
            if value
        )

    return {"memory_context": memory_context}


def route_after_load_memory(
    state: IntermediateState,
) -> Literal["conversation_history", "user_preferences", "supervisor_agent"]:
    """Bypass the LLM for deterministic memory-profile responses."""
    if is_conversation_history_query(state.get("active_query", "")):
        return "conversation_history"
    if is_user_preference_query(state.get("active_query", "")):
        return "user_preferences"
    return "supervisor_agent"


def answer_conversation_history(state: IntermediateState) -> dict:
    """Answer a verified customer's history query from structured Redis records."""
    questions = state.get("recent_questions", [])
    if not questions:
        content = "Redis 短期记忆中暂时没有找到您之前提出的问题。"
    else:
        lines = ["根据 Redis 短期记忆，您最近提出过以下问题（从近到远）："]
        lines.extend(
            f"{index}. {question}" for index, question in enumerate(questions, 1)
        )
        content = "\n".join(lines)
    return {"messages": [AIMessage(content=content)]}


def answer_user_preferences(state: IntermediateState) -> dict:
    """Answer preference queries directly from the verified Redis profile."""
    customer_id = state.get("customer_id", "")
    preferences = load_user_preferences(customer_id=customer_id)
    if not preferences:
        content = "Redis 用户偏好中暂时没有找到您已保存的显式偏好。"
    else:
        lines = ["根据 Redis 用户偏好，您已保存以下设置："]
        for index, preference in enumerate(preferences, 1):
            lines.append(
                f"{index}. {preference['content']}"
                f"（记录时间：{preference['recorded_at']}）"
            )
        content = "\n".join(lines)
    return {"messages": [AIMessage(content=content)]}


def query_router(
    state: IntermediateState,
    runtime: Runtime[Context],
) -> dict:
    """Route query based on verification needs.

    Logic:
    1. If customer already verified from earlier in the thread → supervisor_agent
    2. If query needs verification → verify_customer
    3. Otherwise → supervisor_agent
    """
    last_message = state["messages"][-1]
    active_query = state.get("active_query", "")
    if isinstance(last_message, HumanMessage):
        active_query = content_to_text(getattr(last_message, "content", "")).strip()

    # Already verified? Skip the classification model on later turns.
    if state.get("customer_id"):
        return {
            "active_query": active_query,
            "requires_verification": False,
        }

    # Clear private-data requests use a deterministic security rule. The model is
    # reserved for ambiguous intent instead of deciding the entire security boundary.
    if is_sensitive_customer_query(active_query):
        return {
            "active_query": active_query,
            "intent": "personal_data",
            "requires_verification": True,
        }

    # Not already verified - classify ambiguous queries.
    model = runtime.context.model if runtime.context is not None else DEFAULT_MODEL
    query_classification = classify_query_intent(
        active_query, model=model
    )

    # Route based on classification
    return {
        "active_query": active_query,
        "intent": query_classification.get("intent", "general"),
        "requires_verification": bool(
            query_classification.get("requires_verification")
        ),
    }


def route_after_query_router(
    state: IntermediateState,
) -> Literal["verify_customer", "load_memory"]:
    """Conditional edge for the identity-verification branch."""
    if state.get("customer_id") or not state.get("requires_verification"):
        return "load_memory"
    return "verify_customer"


def verify_customer(
    state: IntermediateState,
    runtime: Runtime[Context],
) -> Command[Literal["load_memory", "collect_email"]]:
    """Ensure we have a valid customer email and set the `customer_id` in state.

    Uses Command to explicitly route based on result.
    """
    # Get last message from user
    last_message = state["messages"][-1]

    # Try to extract email using structured output
    model = runtime.context.model if runtime.context is not None else DEFAULT_MODEL
    email_extractor = create_email_extractor(model=model)
    extraction = email_extractor.invoke([last_message])

    # If we have an email, attempt to validate it
    if extraction["email"]:
        customer = validate_customer_email(extraction["email"])

        if customer:
            # Keep the customer's request as the latest conversational task. Adding
            # a verification AI message here would make the supervisor answer that
            # acknowledgement instead of the original request.
            return Command(
                update={"customer_id": customer.customer_id},
                goto="load_memory",
            )
        else:
            # Email not found → Try again
            return Command(
                update={
                    "messages": [
                        AIMessage(
                            content=f"I couldn't find '{extraction['email']}' in our system. Please check and try again."
                        )
                    ]
                },
                goto="collect_email",
            )

    # No email detected → Ask for it
    return Command(
        update={
            "messages": [
                AIMessage(
                    content="查询您的账户或订单前需要验证身份，请提供 TechHub 账户绑定的邮箱地址。"
                )
            ]
        },
        goto="collect_email",
    )


def collect_email(state: IntermediateState) -> Command[Literal["verify_customer"]]:
    """Dedicated node for collecting human input via interrupt."""
    user_input = interrupt(value="请输入 TechHub 账户绑定的邮箱地址：")
    return Command(
        update={"messages": [HumanMessage(content=user_input)]}, goto="verify_customer"
    )


def save_memory(
    state: IntermediateState,
    config: RunnableConfig,
    runtime: Runtime[Context],
) -> dict:
    """Persist the final customer-support exchange for verified users."""
    if config.get("metadata", {}).get("skip_memory_persistence"):
        return {}

    customer_id = state.get("customer_id")
    active_query = state.get("active_query", "")
    final_response = ""

    for message in reversed(state.get("messages", [])):
        if isinstance(message, AIMessage):
            final_response = message.content
            break

    if customer_id and active_query and final_response:
        session_id = get_session_id(config)
        model = (
            runtime.context.model if runtime.context is not None else DEFAULT_MODEL
        )

        def archive_callback(archived_items: list[dict]) -> bool:
            return archive_session_memory_chunk(
                customer_id=customer_id,
                session_id=session_id,
                archived_items=archived_items,
                model=model,
            )

        short_term_saved = save_conversation_memory(
            customer_id=customer_id,
            session_id=session_id,
            user_message=active_query,
            agent_response=final_response,
            archive_callback=(
                archive_callback if DEFAULT_LONG_TERM_MEMORY_ENABLED else None
            ),
        )
        if not short_term_saved:
            logger.warning(
                "Redis short-term memory was not saved for customer=%s session=%s",
                customer_id,
                session_id,
            )
        if should_extract_long_term_memory(
            active_query
        ) and not is_user_preference_query(active_query):
            try:
                memories = extract_long_term_memories(
                    active_query,
                    final_response,
                    model=model,
                )
                existing_preferences = load_user_preferences(customer_id=customer_id)
                resolved_preferences = resolve_preference_conflicts(
                    existing_preferences=existing_preferences,
                    extracted_preferences=memories,
                    session_id=session_id,
                    model=model,
                )
                preferences_saved = save_user_preferences(
                    customer_id=customer_id,
                    preferences=resolved_preferences,
                )
                if not memories or not preferences_saved:
                    logger.warning(
                        "No preference was extracted or saved for explicit memory request "
                        "customer=%s session=%s",
                        customer_id,
                        session_id,
                    )
            except Exception as exc:
                logger.warning("Redis preference persistence skipped: %s", exc)

    return {}


# ============================================================================
# FACTORY FUNCTION
# ============================================================================


def create_supervisor_hitl_agent(
    sql_agent,
    docs_agent,
    use_checkpointer: bool = True,
):
    """Create customer verification + supervisor agent with HITL.

    This creates a complete verification graph that:
    - Classifies if query needs identity verification
    - Collects and validates customer email (HITL)
    - Routes to supervisor agent for query handling
    - Remembers customer_id across conversation

    Args:
        sql_agent: Pre-configured SQL agent used for structured data queries.
        docs_agent: Pre-configured documentation agent used for RAG queries.
        use_checkpointer: Whether to include a checkpointer for persistence.
                         - True (default): Use MemorySaver for local development
                         - False: No checkpointer (for LangGraph API deployment)

    Returns:
        Compiled verification graph with HITL and supervisor routing.

    Examples:
        >>> from agents import create_docs_agent, create_sql_agent
        >>> agent = create_supervisor_hitl_agent(
        ...     sql_agent=create_sql_agent(),
        ...     docs_agent=create_docs_agent(),
        ... )
    """
    # Instantiate supervisor agent (which wraps the sub-agents as tools)
    supervisor_agent = create_supervisor_agent(
        sql_agent=sql_agent,
        docs_agent=docs_agent,
        state_schema=IntermediateState,
        use_checkpointer=use_checkpointer,
    )

    # Build the verification graph
    workflow = StateGraph(
        input_schema=MessagesState,
        state_schema=IntermediateState,
        output_schema=MessagesState,
        context_schema=Context,
    )

    # Add nodes
    workflow.add_node("load_memory", load_memory)
    workflow.add_node("query_router", query_router)
    workflow.add_node("verify_customer", verify_customer)
    workflow.add_node("collect_email", collect_email)
    workflow.add_node("conversation_history", answer_conversation_history)
    workflow.add_node("user_preferences", answer_user_preferences)
    workflow.add_node("supervisor_agent", supervisor_agent)
    workflow.add_node("save_memory", save_memory)

    # Set entry point
    workflow.add_edge(START, "query_router")
    workflow.add_conditional_edges(
        "query_router",
        route_after_query_router,
        {
            "verify_customer": "verify_customer",
            "load_memory": "load_memory",
        },
    )
    workflow.add_conditional_edges(
        "load_memory",
        route_after_load_memory,
        {
            "conversation_history": "conversation_history",
            "user_preferences": "user_preferences",
            "supervisor_agent": "supervisor_agent",
        },
    )
    workflow.add_edge("conversation_history", "save_memory")
    workflow.add_edge("user_preferences", "save_memory")
    workflow.add_edge("supervisor_agent", "save_memory")
    workflow.add_edge("save_memory", END)

    # Compile with optional checkpointer
    if use_checkpointer:
        return workflow.compile(
            checkpointer=MemorySaver(), name="supervisor_hitl_agent"
        )
    else:
        return workflow.compile(name="supervisor_hitl_agent")
