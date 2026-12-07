import pandas as pd
import requests
import streamlit as st

from tools import _empty_cart_df, _write_cart_df

API_BASE = "http://127.0.0.1:8000"

st.set_page_config(
    page_title="AI E-Commerce Multi-Agent Support",
    page_icon="🛒",
    layout="wide",
)

st.title("🛒 E-Commerce Multi-Agent Support System")
st.caption("Managing Agent → Order Agent (Cart / Order Query) & Support Agent (FAQ RAG / Gmail Escalation)")


def fetch_state() -> dict:
    try:
        res = requests.get(f"{API_BASE}/state", timeout=10)
        res.raise_for_status()
        return res.json()
    except Exception:
        return {"products": [], "cart": [], "orders": [], "faq": "Backend not reachable."}


state = fetch_state()

left_col, right_col = st.columns([1.25, 1], gap="large")

# ------------------------------------------------------------------
# Left Column: Customer Chat Interface
# ------------------------------------------------------------------
with left_col:
    st.subheader("💬 Customer Assistant")

    if "messages" not in st.session_state:
        st.session_state.messages = [
            {
                "role": "assistant",
                "content": (
                    "Hi! I can help you browse products, add items to your cart, check your "
                    "order status, answer store FAQs, or escalate complex issues to our team."
                ),
            }
        ]

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    user_prompt = st.chat_input("e.g., Add 2 Mechanical Gaming Keyboards to my cart...")
    if user_prompt:
        st.session_state.messages.append({"role": "user", "content": user_prompt})
        with st.chat_message("user"):
            st.markdown(user_prompt)

        with st.chat_message("assistant"):
            with st.spinner("Managing Agent routing your request..."):
                try:
                    resp = requests.post(
                        f"{API_BASE}/chat",
                        json={"query": user_prompt},
                        timeout=120,
                    )
                    if resp.status_code == 200:
                        reply = resp.json()["response"]
                    else:
                        reply = f"⚠️ {resp.json().get('detail', 'Request failed.')}"
                except Exception as exc:
                    reply = f"❌ Connection error: {exc}"
                st.markdown(reply)

        st.session_state.messages.append({"role": "assistant", "content": reply})
        st.rerun()

# ------------------------------------------------------------------
# Right Column: Appended Cart, FAQ Document, Products & Orders
# ------------------------------------------------------------------
with right_col:
    st.subheader("📦 Live Store Data & Documents")

    tab_cart, tab_faq, tab_products, tab_orders = st.tabs(
        ["🛒 Appended Cart", "📄 FAQ Document", "🏷️ Products", "🚚 Orders"]
    )

    with tab_cart:
        st.markdown("**Live `cart.xlsx` Contents**")
        cart_df = pd.DataFrame(state["cart"])
        if cart_df.empty:
            st.info("Your cart is currently empty. Ask the assistant to add a product!")
        else:
            st.dataframe(cart_df, use_container_width=True, hide_index=True)
            total_val = pd.to_numeric(cart_df["Subtotal (INR)"], errors="coerce").sum()
            st.metric("Cart Grand Total", f"₹{total_val:,.2f}")
        if st.button("🗑️ Clear All Cart Items"):
            _write_cart_df(_empty_cart_df())
            st.rerun()

    with tab_faq:
        st.markdown("**Knowledge Base (`faq.md`)**")
        st.markdown(state["faq"])

    with tab_products:
        st.markdown("**Available Catalog (`products.xlsx`)**")
        st.dataframe(pd.DataFrame(state["products"]), use_container_width=True, hide_index=True)

    with tab_orders:
        st.markdown("**Customer Orders (`order_detail.xlsx`)**")
        st.dataframe(pd.DataFrame(state["orders"]), use_container_width=True, hide_index=True)