import streamlit as st
import pandas as pd
import psycopg2
import psycopg2.extras
import os
from typing import List, Dict

# --- POSTGRESQL CONFIGURATION ---
DB_HOST = os.environ.get("DB_HOST", "localhost")
DB_NAME = os.environ.get("DB_NAME", "supermarket")
DB_USER = os.environ.get("DB_USER", "postgres")
DB_PASSWORD = os.environ.get("DB_PASSWORD", "ammu@123")

# --- DATABASE HELPERS ---
@st.cache_resource
def get_db_connection():
    """Establishes and caches a PostgreSQL database connection."""
    try:
        conn = psycopg2.connect(
            host=DB_HOST,
            database=DB_NAME,
            user=DB_USER,
            password=DB_PASSWORD
        )
        return conn
    except psycopg2.Error as e:
        st.error(f"Database connection error: {e}")
        return None

@st.cache_data(ttl=300)
def load_products_from_db() -> List[Dict]:
    """
    Loads product data from the PostgreSQL database.
    """
    conn = get_db_connection()
    if not conn:
        return []

    try:
        with conn.cursor(cursor_factory=psycopg2.extras.DictCursor) as cur:
            cur.execute("SELECT * FROM products ORDER BY product_id")
            products = cur.fetchall()
            return [dict(p) for p in products]
    except psycopg2.Error as e:
        st.error(f"Error fetching products from database: {e}")
        return []

def update_products_in_db(df: pd.DataFrame):
    """
    Updates the products table using an UPSERT strategy.
    This handles both existing products and new ones added by the admin.
    """
    conn = get_db_connection()
    if not conn:
        st.error("Database connection failed. Changes were not saved.")
        return

    try:
        # Convert NumPy types to Python types
        df = df.astype({
            'quantity': 'int',
            'price': 'float'
        })

        # Drop any empty rows that might have been added
        df.dropna(how='all', inplace=True)
        
        # Prepare data for UPSERT
        records = df.to_records(index=False).tolist()

        # The UPSERT query handles both new and existing products
        query = """
        INSERT INTO products (product_id, product_name, brand, description, category, price, quantity, offer)
        VALUES %s
        ON CONFLICT (product_id) DO UPDATE
        SET
            product_name = EXCLUDED.product_name,
            brand = EXCLUDED.brand,
            description = EXCLUDED.description,
            category = EXCLUDED.category,
            price = EXCLUDED.price,
            quantity = EXCLUDED.quantity,
            offer = EXCLUDED.offer
        """
        
        with conn.cursor() as cur:
            psycopg2.extras.execute_values(cur, query, records)
        
        conn.commit()
        load_products_from_db.clear()
        st.success("Database updated successfully! Please refresh the page to see changes.")
        st.rerun() # Re-run the app to display the updated data

    except psycopg2.Error as e:
        st.error(f"Error updating database: {e}")
        conn.rollback()

# --- ADMIN UI (Conditional based on login and role) ---
if 'is_logged_in' in st.session_state and st.session_state['is_logged_in'] and st.session_state['user_role'] == 'admin':
    st.title("⚙️ Admin Panel")
    st.subheader("Manage Product Inventory in Real-time")

    products_list = load_products_from_db()
    products_df = pd.DataFrame(products_list)

    if not products_df.empty:
        st.write("You can directly edit the product details in the table below. Click 'Save' to update the database.")
        
        # Streamlit's data_editor allows real-time editing of the DataFrame
        edited_df = st.data_editor(
            products_df,
            num_rows="dynamic",
            key="inventory_editor"
        )

        if st.button("Save Changes to Inventory"):
            update_products_in_db(edited_df)
    else:
        st.warning("No products to display. Add some to the database.")

else:
    st.warning("You must be logged in as an administrator to access this panel. Please log in on the home page.")