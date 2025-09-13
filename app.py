import streamlit as st
import os

st.set_page_config(page_title="Nival Supermarket", page_icon="🛒", layout="centered")

# --- SESSION STATE ---
if 'is_logged_in' not in st.session_state:
    st.session_state['is_logged_in'] = False
if 'username' not in st.session_state:
    st.session_state['username'] = ""
if 'user_role' not in st.session_state:
    st.session_state['user_role'] = None
if 'user_email' not in st.session_state:
    st.session_state['user_email'] = ""

def handle_login(name: str, email: str, mobile: str):
    if email == "admin@nival.com" and mobile == "1234567890":
        st.session_state['is_logged_in'] = True
        st.session_state['username'] = "Admin"
        st.session_state['user_role'] = "admin"
        st.session_state['user_email'] = email
        st.success("Admin login successful! Redirecting...")
    elif name and email and mobile and len(mobile) == 10 and mobile.isdigit():
        st.session_state['is_logged_in'] = True
        st.session_state['username'] = name
        st.session_state['user_role'] = "user"
        st.session_state['user_email'] = email
        st.success(f"Login successful! Welcome, {name}. 👋")
    else:
        st.error("Invalid login details. Please fill in all fields correctly.")
        st.session_state['is_logged_in'] = False
        return
    st.rerun()

def logout():
    st.session_state['is_logged_in'] = False
    st.session_state['username'] = ""
    st.session_state['user_role'] = None
    st.session_state['user_email'] = ""
    st.success("You have been logged out.")
    st.rerun()

st.title("🛒 Welcome to Nival Supermarket")

if not st.session_state['is_logged_in']:
    st.header("Please log in to continue")
    with st.form("login_form"):
        name = st.text_input("Your Name")
        email = st.text_input("Email")
        mobile = st.text_input("Mobile Number (10 digits)", max_chars=10)
        submitted = st.form_submit_button("Log In")
        if submitted:
            handle_login(name, email, mobile)
else:
    st.sidebar.success(f"Logged in as: {st.session_state.username} ({st.session_state.user_role})")
    st.sidebar.button("Logout", on_click=logout)
    
    if st.session_state['user_role'] == "user":
        st.info("Go to [User Chatbot](chatbot.py) in the sidebar to start shopping!")
    elif st.session_state['user_role'] == "admin":
        st.info("Go to [Admin Panel](admin_panel.py) in the sidebar to manage products.")
