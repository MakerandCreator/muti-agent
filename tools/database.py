"""Safe structured-data tools for the TechHub support agents."""

from __future__ import annotations

import json
from decimal import Decimal
from typing import Any

import sqlglot
from langchain.tools import tool
from langchain_community.utilities import SQLDatabase
from sqlalchemy import text

from config import (
    DEFAULT_DATABASE_URL,
    DEFAULT_DB_CONNECT_TIMEOUT_SECONDS,
    DEFAULT_SQL_MAX_RESULT_CHARS,
    DEFAULT_SQL_MAX_ROWS,
    DEFAULT_SQL_AGENT_DATABASE_URL,
)

# Module-level database connection (lazy loaded)
_db = None
_sql_agent_db = None
ALLOWED_SQL_TABLES = {"customers", "orders", "order_items", "products"}


def get_database():
    """Lazily create the configured MySQL or local SQLite connection."""
    global _db
    if _db is None:
        engine_args: dict[str, Any] = {"pool_pre_ping": True}
        if DEFAULT_DATABASE_URL.startswith("mysql"):
            engine_args["connect_args"] = {
                "connect_timeout": DEFAULT_DB_CONNECT_TIMEOUT_SECONDS,
                "read_timeout": DEFAULT_DB_CONNECT_TIMEOUT_SECONDS,
                "write_timeout": DEFAULT_DB_CONNECT_TIMEOUT_SECONDS,
            }
            engine_args.update({"pool_recycle": 1800, "pool_size": 5, "max_overflow": 10})
        else:
            engine_args["connect_args"] = {
                "timeout": DEFAULT_DB_CONNECT_TIMEOUT_SECONDS
            }
        _db = SQLDatabase.from_uri(DEFAULT_DATABASE_URL, engine_args=engine_args)
    return _db


def get_sql_agent_database():
    """Lazily create the SQL Agent's independently configurable read connection."""
    global _sql_agent_db
    if _sql_agent_db is None:
        engine_args: dict[str, Any] = {"pool_pre_ping": True}
        if DEFAULT_SQL_AGENT_DATABASE_URL.startswith("mysql"):
            engine_args["connect_args"] = {
                "connect_timeout": DEFAULT_DB_CONNECT_TIMEOUT_SECONDS,
                "read_timeout": DEFAULT_DB_CONNECT_TIMEOUT_SECONDS,
                "write_timeout": DEFAULT_DB_CONNECT_TIMEOUT_SECONDS,
            }
            engine_args.update({"pool_recycle": 1800, "pool_size": 5, "max_overflow": 10})
        else:
            engine_args["connect_args"] = {
                "timeout": DEFAULT_DB_CONNECT_TIMEOUT_SECONDS
            }
        _sql_agent_db = SQLDatabase.from_uri(
            DEFAULT_SQL_AGENT_DATABASE_URL,
            engine_args=engine_args,
            include_tables=sorted(ALLOWED_SQL_TABLES),
        )
    return _sql_agent_db


def extract_values(result):
    """Convert SQLDatabase query results (list of dicts) to list of tuples (values only)."""
    return [tuple(row.values()) for row in result]


def _execute_parameters(query: str, parameters: dict[str, Any]):
    """Execute an application-owned parameterized read query."""
    return get_database()._execute(text(query), parameters=parameters)


def find_customer_by_email(email: str) -> tuple[str, str] | None:
    """Return the customer id and name for an exact email match."""
    result = _execute_parameters(
        """
        SELECT customer_id, name
        FROM customers
        WHERE email = :email
        """,
        {"email": email},
    )
    values = extract_values(result)
    if not values:
        return None
    customer_id, name = values[0]
    return str(customer_id), str(name)


@tool
def get_order_status(order_id: str) -> str:
    """Get status, dates, and tracking information for a specific order.

    Note: For order total, calculate from items using get_order_item_price().

    Args:
        order_id: The order ID (e.g., "ORD-2024-0123")

    Returns:
        Formatted string with order status, dates, and tracking number.
    """
    result = _execute_parameters(
        """
        SELECT order_id, order_date, status, shipped_date, tracking_number
        FROM orders
        WHERE order_id = :order_id
        """,
        {"order_id": order_id},
    )
    result = extract_values(result)

    if not result:
        return f"Order {order_id} not found."

    order_id, order_date, status, shipped_date, tracking_number = result[0]

    response = f"Order {order_id}:\n"
    response += f"- Status: {status}\n"
    response += f"- Order Date: {order_date}\n"

    if shipped_date:
        response += f"- Shipped Date: {shipped_date}\n"
    if tracking_number:
        response += f"- Tracking Number: {tracking_number}\n"

    return response


@tool
def get_order_items(order_id: str) -> str:
    """Get list of items in a specific order with product IDs and quantities.

    Note: For pricing, use get_order_item_price() for historical price paid, or get_product_info() for current price.

    Args:
        order_id: The order ID (e.g., "ORD-2024-0123")

    Returns:
        Formatted string with product IDs and quantities (no prices).
    """
    result = _execute_parameters(
        """
        SELECT product_id, quantity
        FROM order_items
        WHERE order_id = :order_id
        """,
        {"order_id": order_id},
    )
    result = extract_values(result)

    if not result:
        return f"No items found for order {order_id}."

    response = f"Items in order {order_id}:\n"
    for product_id, quantity in result:
        response += f"- Product ID: {product_id}, Quantity: {quantity}\n"

    return response


@tool
def get_product_info(product_identifier: str) -> str:
    """Get product details by product name or product ID.

    Args:
        product_identifier: Product name (e.g., "MacBook Air") or product ID (e.g., "TECH-LAP-001")

    Returns:
        Formatted string with product name, category, price, and stock status.
    """
    # Try exact ID match first
    result = _execute_parameters(
        """
        SELECT product_id, name, category, price, in_stock
        FROM products
        WHERE product_id = :product_identifier
        """,
        {"product_identifier": product_identifier},
    )
    result = extract_values(result)

    # If no exact match, try fuzzy name search
    if not result:
        result = _execute_parameters(
            """
            SELECT product_id, name, category, price, in_stock
            FROM products
            WHERE name LIKE :product_name
            LIMIT 1
            """,
            {"product_name": f"%{product_identifier}%"},
        )
        result = extract_values(result)

    if not result:
        return f"Product '{product_identifier}' not found."

    product_id, name, category, price, in_stock = result[0]
    stock_status = "In Stock" if in_stock else "Out of Stock"

    return f"{name} ({product_id})\n- Category: {category}\n- Price: ${price:.2f}\n- Status: {stock_status}"


@tool
def get_order_item_price(order_id: str, product_id: str) -> str:
    """Get the historical price paid for a specific item in an order.

    Use this to get the actual price the customer paid at time of purchase,
    which may differ from the current retail price from get_product_info().

    Args:
        order_id: The order ID (e.g., "ORD-2024-0123")
        product_id: The product ID (e.g., "TECH-LAP-001")

    Returns:
        Formatted string with historical price per unit.
    """
    result = _execute_parameters(
        """
        SELECT price_per_unit, quantity
        FROM order_items
        WHERE order_id = :order_id AND product_id = :product_id
        """,
        {"order_id": order_id, "product_id": product_id},
    )
    result = extract_values(result)

    if not result:
        return f"Item {product_id} not found in order {order_id}."

    price, quantity = result[0]
    return f"Historical price for {product_id} in {order_id}: ${price:.2f} per unit (quantity: {quantity})"


@tool
def get_customer_orders(customer_id: str) -> str:
    """Get recent orders for a customer.

    Note: For order totals, calculate from items using get_order_item_price().

    Args:
        customer_id: The customer ID (e.g., "CUST-XYZ")
        runtime: Runtime context (provides access to state)

    Returns:
        Formatted list of recent orders with order ID, date, and status.
    """

    result = _execute_parameters(
        """
        SELECT order_id, order_date, status
        FROM orders
        WHERE customer_id = :customer_id
        ORDER BY order_date DESC
        """,
        {"customer_id": customer_id},
    )
    result = extract_values(result)

    if not result:
        return f"No orders found for customer {customer_id}."

    response = "Recent orders:\n"
    for order_id, order_date, status in result:
        response += f"- {order_id}: {order_date}, {status}\n"

    return response


# Base SQL execution tool
def validate_and_limit_sql(query: str) -> str:
    """Parse one read-only query and enforce a hard result-row limit."""
    dialect = "mysql" if DEFAULT_SQL_AGENT_DATABASE_URL.startswith("mysql") else "sqlite"
    try:
        statements = sqlglot.parse(query, read=dialect)
    except sqlglot.errors.ParseError as exc:
        raise ValueError(f"Invalid SQL: {exc}") from exc

    if len(statements) != 1 or statements[0] is None:
        raise ValueError("Exactly one SQL statement is allowed.")

    statement = statements[0]
    forbidden_keys = {
        "alter",
        "command",
        "create",
        "delete",
        "drop",
        "grant",
        "insert",
        "into",
        "merge",
        "replace",
        "revoke",
        "truncate",
        "update",
        "use",
    }
    if not statement.find(sqlglot.exp.Select):
        raise ValueError("Only SELECT queries are allowed.")
    if any(node.key.lower() in forbidden_keys for node in statement.walk()):
        raise ValueError("Query contains a forbidden SQL operation.")

    referenced_tables = {
        table.name.lower() for table in statement.find_all(sqlglot.exp.Table)
    }
    disallowed_tables = referenced_tables - ALLOWED_SQL_TABLES
    if disallowed_tables:
        raise ValueError(
            "Query references tables outside the support allowlist: "
            + ", ".join(sorted(disallowed_tables))
        )

    # Fetch one extra row so the tool can report truncation without returning it.
    current_limit = statement.args.get("limit")
    current_limit_value = None
    if current_limit is not None and current_limit.expression is not None:
        try:
            current_limit_value = int(current_limit.expression.name)
        except (TypeError, ValueError):
            current_limit_value = None
    if current_limit_value is None or current_limit_value > DEFAULT_SQL_MAX_ROWS + 1:
        statement = statement.limit(DEFAULT_SQL_MAX_ROWS + 1)
    return statement.sql(dialect=dialect)


def _json_default(value: Any) -> str | float:
    if isinstance(value, Decimal):
        return float(value)
    return str(value)


def run_safe_sql(query: str) -> dict[str, Any]:
    """Execute validated SQL and return a bounded, structured result."""
    safe_query = validate_and_limit_sql(query)
    rows = list(get_sql_agent_database()._execute(safe_query))
    truncated = len(rows) > DEFAULT_SQL_MAX_ROWS
    rows = rows[:DEFAULT_SQL_MAX_ROWS]

    payload: dict[str, Any] = {
        "row_count": len(rows),
        "truncated": truncated,
        "rows": rows,
    }
    serialized = json.dumps(payload, ensure_ascii=False, default=_json_default)
    if len(serialized) > DEFAULT_SQL_MAX_RESULT_CHARS:
        preview_rows: list[dict[str, Any]] = []
        for row in rows:
            candidate = {**payload, "rows": [*preview_rows, row], "truncated": True}
            candidate_text = json.dumps(
                candidate, ensure_ascii=False, default=_json_default
            )
            if len(candidate_text) > DEFAULT_SQL_MAX_RESULT_CHARS:
                break
            preview_rows.append(row)
        payload["rows"] = preview_rows
        payload["truncated"] = True
        payload["returned_rows"] = len(preview_rows)
    return payload


@tool
def execute_sql(query: str) -> str:
    """Execute a SELECT query against the TechHub database.

    Safety: Only SELECT queries allowed - no INSERT/UPDATE/DELETE/etc.
    """
    try:
        return json.dumps(
            run_safe_sql(query),
            ensure_ascii=False,
            default=_json_default,
        )
    except Exception as exc:
        return f"SQL Error: {exc}"
