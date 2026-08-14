CREATE TABLE IF NOT EXISTS techhub.customers (
    customer_id VARCHAR(64) PRIMARY KEY,
    email VARCHAR(255) NOT NULL UNIQUE,
    name VARCHAR(255) NOT NULL,
    phone VARCHAR(64),
    city VARCHAR(128) NOT NULL,
    state VARCHAR(64) NOT NULL,
    segment ENUM('Consumer', 'Corporate', 'Home Office') NOT NULL
) ENGINE=InnoDB;

CREATE TABLE IF NOT EXISTS techhub.products (
    product_id VARCHAR(64) PRIMARY KEY,
    name VARCHAR(255) NOT NULL,
    category ENUM('Laptops', 'Monitors', 'Keyboards', 'Audio', 'Accessories') NOT NULL,
    price DECIMAL(12, 2) NOT NULL,
    in_stock BOOLEAN NOT NULL
) ENGINE=InnoDB;

CREATE TABLE IF NOT EXISTS techhub.orders (
    order_id VARCHAR(64) PRIMARY KEY,
    customer_id VARCHAR(64) NOT NULL,
    order_date DATE NOT NULL,
    status ENUM('Processing', 'Shipped', 'Delivered', 'Cancelled') NOT NULL,
    shipped_date DATE,
    tracking_number VARCHAR(128),
    total_amount DECIMAL(12, 2) NOT NULL,
    CONSTRAINT fk_orders_customer FOREIGN KEY (customer_id)
        REFERENCES techhub.customers(customer_id)
) ENGINE=InnoDB;

CREATE TABLE IF NOT EXISTS techhub.order_items (
    order_item_id INTEGER PRIMARY KEY,
    order_id VARCHAR(64) NOT NULL,
    product_id VARCHAR(64) NOT NULL,
    quantity INTEGER NOT NULL,
    price_per_unit DECIMAL(12, 2) NOT NULL,
    CONSTRAINT fk_items_order FOREIGN KEY (order_id)
        REFERENCES techhub.orders(order_id),
    CONSTRAINT fk_items_product FOREIGN KEY (product_id)
        REFERENCES techhub.products(product_id)
) ENGINE=InnoDB;
