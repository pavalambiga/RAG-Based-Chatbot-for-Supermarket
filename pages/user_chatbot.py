import os
import re
import uuid
from datetime import datetime
from typing import List, Dict, Tuple

import streamlit as st
import pandas as pd
import psycopg2
import psycopg2.extras

# TF-IDF retriever for document similarity
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Gemini LLM wrapper from Langchain
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.schema import HumanMessage

# ---------- POSTGRESQL CONFIGURATION ----------
DB_HOST = os.environ.get("DB_HOST", "localhost")
DB_NAME = os.environ.get("DB_NAME", "supermarket")
DB_USER = os.environ.get("DB_USER", "postgres")
DB_PASSWORD = os.environ.get("DB_PASSWORD", "ammu@123")  # change accordingly
BILLS_DIR = "bills"
os.makedirs(BILLS_DIR, exist_ok=True)

# --- SESSION STATE INITIALIZATION ---
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "cart" not in st.session_state:
    st.session_state.cart = []
if "current_product" not in st.session_state:
    st.session_state.current_product = None
if "user_email" not in st.session_state:
    st.session_state.user_email = ""
if "is_logged_in" not in st.session_state:
    st.session_state.is_logged_in = True
if "user_role" not in st.session_state:
    st.session_state.user_role = "user"

# ---------- GEMINI LLM ----------
API_KEY = os.environ.get("GOOGLE_API_KEY", "").strip()
if not API_KEY:
    st.error("Google API key not found. Set environment variable GOOGLE_API_KEY before running.")
    st.stop()

llm = ChatGoogleGenerativeAI(model="gemini-2.5-pro", temperature=0.0, google_api_key=API_KEY)

# ---------- DATABASE HELPERS ----------
@st.cache_resource
def get_db_connection():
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
    conn = get_db_connection()
    if not conn:
        return []
    try:
        with conn.cursor(cursor_factory=psycopg2.extras.DictCursor) as cur:
            cur.execute("SELECT * FROM products")
            products = cur.fetchall()
            return [dict(p) for p in products]
    except psycopg2.Error as e:
        st.error(f"Error fetching products: {e}")
        return []

def update_product_quantity(product_id: str, new_quantity: int):
    conn = get_db_connection()
    if not conn:
        return
    try:
        with conn.cursor() as cur:
            cur.execute(
                "UPDATE products SET quantity = %s WHERE product_id = %s",
                (new_quantity, product_id)
            )
            conn.commit()
            load_products_from_db.clear()
    except psycopg2.Error as e:
        st.error(f"Error updating product quantity: {e}")
        conn.rollback()

# ---------- RAG RETRIEVER ----------
@st.cache_resource
def build_retriever(products: List[Dict]):
    docs = []
    ids = []
    for p in products:
        text = f"Brand: {p['brand']}. Product: {p['product_name']}. {p['description']}. Category: {p['category']}. Offer: {p['offer']}"
        docs.append(text)
        ids.append(p['product_id'])
    vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
    tfidf = vectorizer.fit_transform(docs) if docs else None
    return {"vectorizer": vectorizer, "tfidf": tfidf, "docs": docs, "ids": ids}

def retrieve_docs(query: str, retriever, products: List[Dict], top_k: int = 3) -> List[Dict]:
    if retriever["tfidf"] is None or not query.strip():
        return []
    q_vec = retriever["vectorizer"].transform([query])
    sims = cosine_similarity(q_vec, retriever["tfidf"])[0]
    top_idx = sims.argsort()[::-1][:top_k]
    results = []
    for idx in top_idx:
        if sims[idx] <= 0:
            continue
        pid = retriever["ids"][idx]
        prod = next((p for p in products if p["product_id"] == pid), None)
        if prod:
            results.append({"score": float(sims[idx]), "product": prod, "doc": retriever["docs"][idx]})
    return results

def search_product_fragment(fragment: str, products: List[Dict]) -> Dict | None:
    fragment_lower = fragment.lower()
    for p in products:
        if fragment_lower in p["product_name"].lower() or fragment_lower in p["brand"].lower():
            return p
    return None

# ---------- ORDER / BILL UTILITIES ----------
def parse_order_from_text(text: str) -> Tuple[int, str]:
    m = re.search(r'\b(\d+)\b', text)
    qty = int(m.group(1)) if m else 0
    cleaned = re.sub(r'\b(order|buy|purchase|want|need|i|please|to|some|packet|packets|piece|pieces|pcs|pc|a|an|the)\b', '', text, flags=re.IGNORECASE)
    cleaned = re.sub(r'\b\d+\b', '', cleaned)
    product_fragment = cleaned.strip(" .?!,")
    return qty, product_fragment

def generate_bill_id() -> str:
    return str(uuid.uuid4()).split('-')[0].upper()

def generate_bill_text(cart: List[Dict], products: List[Dict]) -> Tuple[str, str]:
    if not cart:
        return "You have not ordered anything yet.", None
    product_map = {p['product_id']: p for p in products}
    total_before_discount = 0.0
    total_discount = 0.0
    final_amount = 0.0
    bill_lines = [
        "--- Your Order Summary ---",
        f"Date & Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        "--------------------------"
    ]
    for item in cart:
        product_id = item.get('product_id')
        quantity = item.get('quantity')
        product = product_map.get(product_id)
        if product and quantity > 0:
            item_price = float(product['price'])
            item_name = product['product_name']
            effective_price = item_price
            offer_text = ""
            
            # Use a variable to hold the offer, and check for None
            offer_value = product.get('offer')
            if offer_value: # This check handles both None and empty strings
                offer_lower = offer_value.lower()
                if '10% off' in offer_lower:
                    effective_price = item_price * 0.90
                    offer_text = " (10% OFF)"
                elif '20% off' in offer_lower:
                    effective_price = item_price * 0.80
                    offer_text = " (20% OFF)"
                elif '5% off' in offer_lower:
                    effective_price = item_price * 0.95
                    offer_text = " (5% OFF)"
                elif 'buy 1 get 1' in offer_lower and quantity >= 2:
                    paid_units = (quantity // 2) + (quantity % 2)
                    effective_price = item_price * (paid_units / quantity)
                    offer_text = " (Buy 1 Get 1 Free)"

            total_item_cost = effective_price * quantity
            total_before_discount += item_price * quantity
            total_discount += (item_price * quantity) - total_item_cost
            final_amount += total_item_cost
            bill_lines.append(f"{item_name}{offer_text}: {quantity} x ₹{item_price:.2f} = ₹{total_item_cost:.2f}")
    bill_lines.append("--------------------------")
    bill_lines.append(f"Total before discount: ₹{total_before_discount:.2f}")
    if total_discount > 0:
        bill_lines.append(f"Discount applied: -₹{total_discount:.2f}")
    bill_lines.append(f"**Final Amount: ₹{final_amount:.2f}**")
    bill_id = generate_bill_id()
    bill_text = "\n".join(bill_lines)
    # Save bill
    filename = os.path.join(BILLS_DIR, f"bill_{bill_id}.txt")
    with open(filename, "w", encoding="utf-8") as f:
        f.write(bill_text)
    return bill_text, bill_id

# ---------- EMAIL UTILITY (REMOVED) ----------
# The send_order_confirmation_email function has been removed as requested.

# ---------- LLM ----------
def build_rag_prompt(user_query: str, retrieved: List[Dict], chat_history: List[Dict]) -> str:
    system = """
You are a friendly supermarket assistant. Answer questions about products, prices, quantity, and offers.
Be helpful, upbeat, and use emojis.
"""
    history_text = ""
    for turn in chat_history[-12:]:
        role = "Customer" if turn["role"] == "user" else "Assistant"
        history_text += f"{role}: {turn['text']}\n"
    docs_text = ""
    if retrieved:
        docs_text += "Relevant product info:\n"
        for r in retrieved:
            p = r["product"]
            docs_text += f"- {p['brand']} {p['product_name']}, ₹{p['price']}, qty {p['quantity']}, offer: {p['offer']}\n"
    else:
        docs_text += "No directly relevant product info found.\n"
    prompt = system + "\n--- History ---\n" + history_text + "\n--- Catalog ---\n" + docs_text + f"\nCustomer: {user_query}\nAnswer:"
    return prompt

def call_gemini(prompt: str) -> str:
    try:
        r = llm.invoke([HumanMessage(content=prompt)])
        return r.content.strip()
    except Exception as e:
        return f"(LLM error) Sorry! Something went wrong. ({e})"

# ---------- STREAMLIT UI ----------
if 'is_logged_in' in st.session_state and st.session_state['is_logged_in'] and st.session_state['user_role'] == 'user':
    st.title("🛒 Nival Supermarket Chatbot")
    if 'user_email' not in st.session_state:
        st.session_state.user_email = "user@example.com"

    products = load_products_from_db()
    if not products:
        st.warning("No products found. Please contact admin.")
        st.stop()
    retriever = build_retriever(products)

    # Sidebar catalog
    with st.sidebar:
        st.header("Catalog Sample")
        for p in products[:12]:
            st.write(f"**{p['brand']}** {p['product_name']} — ₹{p['price']} — qty {p['quantity']}" + (f" — {p['offer']}" if p['offer'] else ""))
        st.divider()
        if st.button("Refresh Products"):
            load_products_from_db.clear()
            retriever = build_retriever(load_products_from_db())
            st.rerun()

    # Display previous messages
    for turn in st.session_state.chat_history:
        st.chat_message("user" if turn["role"] == "user" else "assistant").write(turn["text"])

    # Chat input
    user_text = st.chat_input("Ask about products, offers, or place orders (e.g., 'order 2 Amul butter') or 'bill'")
    if user_text:
        st.session_state.chat_history.append({"role": "user", "text": user_text})
        st.rerun()

    # Process last user message
    if st.session_state.chat_history and st.session_state.chat_history[-1]["role"] == "user":
        user_msg = st.session_state.chat_history[-1]["text"]
        low = user_msg.lower().strip()

        # Check for specific availability questions
        if "what is the availability" in low or "do you have" in low or "how many" in low or "price of" in low or "is there an offer on" in low:
            product_name_fragment = re.sub(r'what is the availability of|do you have|how many|price of|is there an offer on', '', low, flags=re.IGNORECASE).strip()
            found_product = search_product_fragment(product_name_fragment, products)
            if found_product:
                product_name = found_product.get("product_name")
                quantity = found_product.get("quantity")
                price = found_product.get("price")
                offer = found_product.get("offer") or "None"
                reply = f"Yes, we have **{product_name}**! We have **{quantity}** units available. The price is **₹{price}**, and the current offer is: **{offer}**."
                st.session_state.chat_history.append({"role": "assistant", "text": reply})
                st.rerun()
            else:
                retrieved = retrieve_docs(user_msg, retriever, products)
                if retrieved:
                    prompt = build_rag_prompt(user_msg, retrieved, st.session_state.chat_history)
                    llm_reply = call_gemini(prompt)
                    st.session_state.chat_history.append({"role": "assistant", "text": llm_reply})
                else:
                    reply = "I'm sorry, I couldn't find that product. Would you like me to suggest something else? ✨"
                    st.session_state.chat_history.append({"role": "assistant", "text": reply})
                st.rerun()

        # Original logic for "offers", "bill", and "order"
        elif low in ("offers", "show offers", "list offers"):
            offers = [f"**{p['brand']}** {p['product_name']} - {p['offer']}" for p in products if p['offer']]
            reply = "Here are our current offers! ✨\n" + ("\n".join(offers) if offers else "No special offers right now. 😊")
            st.session_state.chat_history.append({"role": "assistant", "text": reply})
            st.rerun()
        elif low in ("bill", "show bill", "checkout"):
            if not st.session_state.cart:
                reply = "Your cart is empty! Add products first. 😊"
                st.session_state.chat_history.append({"role": "assistant", "text": reply})
                st.rerun()
            else:
                bill_text, bill_id = generate_bill_text(st.session_state.cart, products)
                reply = f"Here's your bill! 🧾\n{bill_text}"
                st.session_state.chat_history.append({"role": "assistant", "text": reply})
                bill_file = os.path.join(BILLS_DIR, f"bill_{bill_id}.txt")
                with open(bill_file, "rb") as f:
                    st.download_button("Download Bill (TXT)", data=f, file_name=os.path.basename(bill_file), mime="text/plain")
                st.session_state.cart = []
                st.rerun()
        elif any(w in low for w in ["order", "buy", "purchase", "add to cart"]):
            qty, fragment = parse_order_from_text(user_msg)
            if qty <= 0:
                reply = "Please specify a valid quantity. E.g., 'order 2 Amul butter'."
                st.session_state.chat_history.append({"role": "assistant", "text": reply})
                st.rerun()
            product = search_product_fragment(fragment, products)
            if not product:
                retrieved = retrieve_docs(fragment or user_msg, retriever, products)
                product = retrieved[0]["product"] if retrieved else None
            if not product:
                reply = "Product not found. Would you like suggestions or offers instead? ✨"
                st.session_state.chat_history.append({"role": "assistant", "text": reply})
                st.rerun()
            if product["quantity"] < qty:
                reply = f"Only {product['quantity']} units available. Adjust quantity?"
                st.session_state.chat_history.append({"role": "assistant", "text": reply})
                st.rerun()

            st.session_state.cart.append({
                "product_id": product["product_id"],
                "product_name": product["product_name"],
                "quantity": qty,
                "price": product["price"],
                "brand": product["brand"]
            })
            update_product_quantity(product["product_id"], product["quantity"] - qty)
            retriever = build_retriever(load_products_from_db())
            reply = f"Added {qty} x **{product['brand']} {product['product_name']}** to your cart! 🛒"
            st.session_state.chat_history.append({"role": "assistant", "text": reply})
            st.rerun()
        else:
            retrieved = retrieve_docs(user_msg, retriever, products)
            prompt = build_rag_prompt(user_msg, retrieved, st.session_state.chat_history)
            llm_reply = call_gemini(prompt)
            st.session_state.chat_history.append({"role": "assistant", "text": llm_reply})
            st.rerun()

    # Cart & checkout expander
    with st.expander("🛒 Cart & Checkout"):
        if st.session_state.cart:
            st.subheader("Current Cart:")
            product_map = {p['product_id']: p for p in products}
            total_before_discount = 0.0
            total_discount = 0.0
            final_amount = 0.0
            for item in st.session_state.cart:
                p = product_map.get(item["product_id"])
                if p:
                    item_price = float(p['price'])
                    quantity = item['quantity']
                    effective_price = item_price
                    offer_text = ""
                    
                    offer_value = p.get('offer')
                    if offer_value:
                        offer_lower = offer_value.lower()
                        if '10% off' in offer_lower:
                            effective_price = item_price * 0.90
                            offer_text = " (10% OFF)"
                        elif '20% off' in offer_lower:
                            effective_price = item_price * 0.80
                            offer_text = " (20% OFF)"
                        elif '5% off' in offer_lower:
                            effective_price = item_price * 0.95
                            offer_text = " (5% OFF)"
                        elif 'buy 1 get 1' in offer_lower and quantity >= 2:
                            paid_units = (quantity // 2) + (quantity % 2)
                            effective_price = item_price * (paid_units / quantity)
                            offer_text = " (Buy 1 Get 1 Free)"

                    total_item_cost = effective_price * quantity
                    total_before_discount += item_price * quantity
                    total_discount += (item_price * quantity) - total_item_cost
                    final_amount += total_item_cost
                    st.write(f"- **{item['brand']} {item['product_name']}** x {quantity} = ₹{total_item_cost:.2f}{offer_text}")
            st.markdown(f"**Total: ₹{final_amount:.2f}**")

            # ✅ Generate Bill Button
            if st.button("Generate Bill 🧾"):
                bill_text, bill_id = generate_bill_text(st.session_state.cart, products)
                st.text_area("Your Bill:", bill_text, height=300)
                bill_file = os.path.join(BILLS_DIR, f"bill_{bill_id}.txt")
                with open(bill_file, "rb") as f:
                    st.download_button("Download Bill (TXT)", data=f, file_name=os.path.basename(bill_file), mime="text/plain")
                st.session_state.cart = []  # Clear cart after bill
                st.success(f"Bill generated successfully! Bill ID: {bill_id}")

        else:
            st.write("Your cart is empty. Start shopping! 🛒")