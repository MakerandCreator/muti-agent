"""Create the MySQL schema and copy the bundled SQLite demo data."""

from __future__ import annotations

import os
import sqlite3
from pathlib import Path

from dotenv import load_dotenv
from sqlalchemy import create_engine, text


ROOT = Path(__file__).resolve().parents[2]
SOURCE_DB = ROOT / "data" / "structured" / "techhub.db"

DDL = [
    """
    CREATE TABLE IF NOT EXISTS customers (
        customer_id VARCHAR(64) PRIMARY KEY,
        email VARCHAR(255) NOT NULL UNIQUE,
        name VARCHAR(255) NOT NULL,
        phone VARCHAR(64),
        city VARCHAR(128) NOT NULL,
        state VARCHAR(64) NOT NULL,
        segment ENUM('Consumer', 'Corporate', 'Home Office') NOT NULL
    ) ENGINE=InnoDB
    """,
    """
    CREATE TABLE IF NOT EXISTS products (
        product_id VARCHAR(64) PRIMARY KEY,
        name VARCHAR(255) NOT NULL,
        category ENUM('Laptops', 'Monitors', 'Keyboards', 'Audio', 'Accessories') NOT NULL,
        price DECIMAL(12, 2) NOT NULL,
        in_stock BOOLEAN NOT NULL
    ) ENGINE=InnoDB
    """,
    """
    CREATE TABLE IF NOT EXISTS orders (
        order_id VARCHAR(64) PRIMARY KEY,
        customer_id VARCHAR(64) NOT NULL,
        order_date DATE NOT NULL,
        status ENUM('Processing', 'Shipped', 'Delivered', 'Cancelled') NOT NULL,
        shipped_date DATE,
        tracking_number VARCHAR(128),
        total_amount DECIMAL(12, 2) NOT NULL,
        CONSTRAINT fk_orders_customer FOREIGN KEY (customer_id)
            REFERENCES customers(customer_id)
    ) ENGINE=InnoDB
    """,
    """
    CREATE TABLE IF NOT EXISTS order_items (
        order_item_id INTEGER PRIMARY KEY,
        order_id VARCHAR(64) NOT NULL,
        product_id VARCHAR(64) NOT NULL,
        quantity INTEGER NOT NULL,
        price_per_unit DECIMAL(12, 2) NOT NULL,
        CONSTRAINT fk_items_order FOREIGN KEY (order_id)
            REFERENCES orders(order_id),
        CONSTRAINT fk_items_product FOREIGN KEY (product_id)
            REFERENCES products(product_id)
    ) ENGINE=InnoDB
    """,
]

TABLES = {
    "customers": [
        "customer_id",
        "email",
        "name",
        "phone",
        "city",
        "state",
        "segment",
    ],
    "products": ["product_id", "name", "category", "price", "in_stock"],
    "orders": [
        "order_id",
        "customer_id",
        "order_date",
        "status",
        "shipped_date",
        "tracking_number",
        "total_amount",
    ],
    "order_items": [
        "order_item_id",
        "order_id",
        "product_id",
        "quantity",
        "price_per_unit",
    ],
}


def upsert_sql(table: str, columns: list[str]) -> str:
    column_list = ", ".join(columns)
    values = ", ".join(f":{column}" for column in columns)
    primary_key = columns[0]
    updates = ", ".join(
        f"{column} = VALUES({column})" for column in columns if column != primary_key
    )
    return (
        f"INSERT INTO {table} ({column_list}) VALUES ({values}) "
        f"ON DUPLICATE KEY UPDATE {updates}"
    )


def main() -> None:
    load_dotenv(ROOT / ".env")
    database_url = os.getenv("DATABASE_URL", "")
    if not database_url.startswith("mysql"):
        raise SystemExit(
            "DATABASE_URL must point to MySQL, for example "
            "mysql+pymysql://techhub_app:replace-with-app-password@localhost:3306/techhub"
        )

    source = sqlite3.connect(SOURCE_DB)
    source.row_factory = sqlite3.Row
    target = create_engine(database_url, pool_pre_ping=True)
    counts: dict[str, int] = {}

    with target.begin() as connection:
        for ddl in DDL:
            connection.execute(text(ddl))
        for table, columns in TABLES.items():
            rows = [dict(row) for row in source.execute(f"SELECT * FROM {table}")]
            if rows:
                connection.execute(text(upsert_sql(table, columns)), rows)
            counts[table] = len(rows)

    source.close()
    print("MySQL migration complete:")
    for table, count in counts.items():
        print(f"- {table}: {count} rows")


if __name__ == "__main__":
    main()
