"""
Source Database Creation Script
Creates a legacy system database with sample data
"""

import sqlite3
import random
from datetime import datetime, timedelta


def create_source_database(db_path: str):
    """Create source (legacy) database with sample data"""
    
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    
    # Drop existing tables
    cursor.execute("DROP TABLE IF EXISTS order_items")
    cursor.execute("DROP TABLE IF EXISTS orders")
    cursor.execute("DROP TABLE IF EXISTS customers")
    cursor.execute("DROP TABLE IF EXISTS products")
    
    # Create customers table (legacy schema)
    cursor.execute("""
        CREATE TABLE customers (
            customer_id INTEGER PRIMARY KEY,
            customer_name TEXT NOT NULL,
            email_address TEXT,
            phone_number TEXT,
            address_line1 TEXT,
            address_line2 TEXT,
            city_name TEXT,
            state_code TEXT,
            zip_code TEXT,
            country_name TEXT,
            customer_since DATE,
            customer_status TEXT
        )
    """)
    
    # Create products table (legacy schema)
    cursor.execute("""
        CREATE TABLE products (
            product_id INTEGER PRIMARY KEY,
            product_name TEXT NOT NULL,
            product_description TEXT,
            product_category TEXT,
            unit_price REAL,
            stock_quantity INTEGER,
            is_active INTEGER
        )
    """)
    
    # Create orders table (legacy schema)
    cursor.execute("""
        CREATE TABLE orders (
            order_id INTEGER PRIMARY KEY,
            customer_id INTEGER,
            order_date TEXT,
            order_status TEXT,
            total_amount REAL,
            payment_method TEXT,
            shipping_address TEXT,
            FOREIGN KEY (customer_id) REFERENCES customers(customer_id)
        )
    """)
    
    # Create order_items table (legacy schema)
    cursor.execute("""
        CREATE TABLE order_items (
            item_id INTEGER PRIMARY KEY,
            order_id INTEGER,
            product_id INTEGER,
            quantity INTEGER,
            item_price REAL,
            FOREIGN KEY (order_id) REFERENCES orders(order_id),
            FOREIGN KEY (product_id) REFERENCES products(product_id)
        )
    """)
    
    # Generate sample customers
    first_names = ['John', 'Jane', 'Michael', 'Emily', 'David', 'Sarah', 'Robert', 'Lisa', 'William', 'Jennifer']
    last_names = ['Smith', 'Johnson', 'Williams', 'Brown', 'Jones', 'Garcia', 'Miller', 'Davis', 'Rodriguez', 'Martinez']
    cities = ['New York', 'Los Angeles', 'Chicago', 'Houston', 'Phoenix', 'Philadelphia', 'San Antonio', 'San Diego']
    states = ['NY', 'CA', 'IL', 'TX', 'AZ', 'PA', 'TX', 'CA']
    
    customers = []
    for i in range(1, 51):
        first_name = random.choice(first_names)
        last_name = random.choice(last_names)
        name = f"{first_name} {last_name}"
        email = f"{first_name.lower()}.{last_name.lower()}{i}@example.com"
        phone = f"+1-{random.randint(200,999)}-{random.randint(200,999)}-{random.randint(1000,9999)}"
        city_idx = random.randint(0, len(cities)-1)
        city = cities[city_idx]
        state = states[city_idx]
        since_date = (datetime.now() - timedelta(days=random.randint(30, 1000))).strftime('%Y-%m-%d')
        status = random.choice(['active', 'active', 'active', 'inactive'])
        
        customers.append((i, name, email, phone, f"{random.randint(100,9999)} Main St", 
                         f"Apt {random.randint(1,500)}" if random.random() > 0.5 else None,
                         city, state, f"{random.randint(10000,99999)}", "USA", since_date, status))
    
    cursor.executemany("""
        INSERT INTO customers VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, customers)
    
    # Generate sample products
    categories = ['Electronics', 'Clothing', 'Home & Garden', 'Sports', 'Books']
    products = []
    for i in range(1, 31):
        name = f"Product {i}"
        desc = f"Description for product {i}"
        category = random.choice(categories)
        price = round(random.uniform(10, 500), 2)
        stock = random.randint(0, 200)
        active = 1 if random.random() > 0.2 else 0
        
        products.append((i, name, desc, category, price, stock, active))
    
    cursor.executemany("""
        INSERT INTO products VALUES (?, ?, ?, ?, ?, ?, ?)
    """, products)
    
    # Generate sample orders
    orders = []
    order_items = []
    item_id = 1
    
    for i in range(1, 101):
        customer_id = random.randint(1, 50)
        order_date = (datetime.now() - timedelta(days=random.randint(0, 365))).strftime('%Y-%m-%d')
        status = random.choice(['pending', 'completed', 'shipped', 'cancelled'])
        payment = random.choice(['credit_card', 'debit_card', 'paypal', 'bank_transfer'])
        
        # Generate order items
        num_items = random.randint(1, 5)
        total = 0
        for j in range(num_items):
            product_id = random.randint(1, 30)
            quantity = random.randint(1, 5)
            price = round(random.uniform(10, 200), 2)
            total += price * quantity
            
            order_items.append((item_id, i, product_id, quantity, price))
            item_id += 1
        
        orders.append((i, customer_id, order_date, status, round(total, 2), payment, 
                      f"{random.randint(100,9999)} Shipping St, {random.choice(cities)}, {random.choice(states)}"))
    
    cursor.executemany("""
        INSERT INTO orders VALUES (?, ?, ?, ?, ?, ?, ?)
    """, orders)
    
    cursor.executemany("""
        INSERT INTO order_items VALUES (?, ?, ?, ?, ?)
    """, order_items)
    
    conn.commit()
    conn.close()
    
    print(f"✓ Source database created: {db_path}")
    print(f"  - {len(customers)} customers")
    print(f"  - {len(products)} products")
    print(f"  - {len(orders)} orders")
    print(f"  - {len(order_items)} order items")


if __name__ == "__main__":
    create_source_database("data/source_db/legacy_system.db")
