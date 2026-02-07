"""
Target Database Creation Script
Creates a modern system database with updated schema
"""

import sqlite3


def create_target_database(db_path: str):
    """Create target (modern) database with empty schema"""
    
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    
    # Drop existing tables
    cursor.execute("DROP TABLE IF EXISTS purchase_line_items")
    cursor.execute("DROP TABLE IF EXISTS purchases")
    cursor.execute("DROP TABLE IF EXISTS clients")
    cursor.execute("DROP TABLE IF EXISTS inventory")
    
    # Create clients table (modern schema - different column names)
    cursor.execute("""
        CREATE TABLE clients (
            client_id INTEGER PRIMARY KEY,
            client_full_name TEXT NOT NULL,
            email TEXT,
            phone TEXT,
            street_address TEXT,
            city TEXT,
            state TEXT,
            postal_code TEXT,
            country TEXT,
            registration_date DATE,
            account_status TEXT
        )
    """)
    
    # Create inventory table (modern schema - renamed from products)
    cursor.execute("""
        CREATE TABLE inventory (
            inventory_id INTEGER PRIMARY KEY,
            item_name TEXT NOT NULL,
            description TEXT,
            category TEXT,
            price REAL,
            quantity_available INTEGER,
            active_flag INTEGER
        )
    """)
    
    # Create purchases table (modern schema - renamed from orders)
    cursor.execute("""
        CREATE TABLE purchases (
            purchase_id INTEGER PRIMARY KEY,
            client_id INTEGER,
            purchase_date TEXT,
            status TEXT,
            total_price REAL,
            payment_type TEXT,
            delivery_address TEXT,
            FOREIGN KEY (client_id) REFERENCES clients(client_id)
        )
    """)
    
    # Create purchase_line_items table (modern schema - renamed from order_items)
    cursor.execute("""
        CREATE TABLE purchase_line_items (
            line_item_id INTEGER PRIMARY KEY,
            purchase_id INTEGER,
            inventory_id INTEGER,
            qty INTEGER,
            unit_price REAL,
            FOREIGN KEY (purchase_id) REFERENCES purchases(purchase_id),
            FOREIGN KEY (inventory_id) REFERENCES inventory(inventory_id)
        )
    """)
    
    conn.commit()
    conn.close()
    
    print(f"✓ Target database created: {db_path}")
    print("  - Empty schema ready for migration")
    print("  - Tables: clients, inventory, purchases, purchase_line_items")


if __name__ == "__main__":
    create_target_database("data/target_db/modern_system.db")
