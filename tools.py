import os
import smtplib
from datetime import datetime
from email.message import EmailMessage
from pathlib import Path

import chromadb
import pandas as pd
from crewai.tools import tool
from docx import Document as DocxDocument
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

DATA_DIR = Path("data")
PRODUCTS_FILE = DATA_DIR / "products.xlsx"
CART_FILE = DATA_DIR / "cart.xlsx"
ORDERS_FILE = DATA_DIR / "order_detail.xlsx"
FAQ_FILE = DATA_DIR / "FAQ_Document.docx"

CHROMA_PATH = Path("./chroma_faq_db")
_openai_client: OpenAI | None = None
_faq_collection = None


def _get_openai_client() -> OpenAI:
    global _openai_client
    if _openai_client is None:
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise RuntimeError("OPENAI_API_KEY is not set in environment or .env.")
        _openai_client = OpenAI(api_key=api_key)
    return _openai_client


def _get_faq_collection():
    global _faq_collection
    if _faq_collection is None:
        chroma_client = chromadb.PersistentClient(path=str(CHROMA_PATH))
        _faq_collection = chroma_client.get_or_create_collection(name="ecommerce_faqs")
    return _faq_collection


def extract_docx_text(docx_path: Path) -> str:
    """Extract non-empty paragraphs and table rows from a .docx file."""
    doc = DocxDocument(docx_path)
    parts: list[str] = []

    for para in doc.paragraphs:
        text = para.text.strip()
        if text:
            parts.append(text)

    for table in doc.tables:
        for row in table.rows:
            cells = [cell.text.strip().replace("\n", " ") for cell in row.cells if cell.text.strip()]
            if cells:
                parts.append(" | ".join(cells))

    return "\n\n".join(parts) if parts else "FAQ_Document.docx is empty."


def chunk_faq_text(text: str, max_chars: int = 800) -> list[str]:
    """Split extracted FAQ text into manageable chunks for embeddings."""
    blocks = [b.strip() for b in text.split("\n\n") if b.strip()]
    chunks: list[str] = []
    current = ""

    for block in blocks:
        if len(current) + len(block) + 2 <= max_chars:
            current = f"{current}\n\n{block}".strip()
        else:
            if current:
                chunks.append(current)
            current = block

    if current:
        chunks.append(current)

    return chunks


def index_faq_docx(force: bool = False) -> int:
    """Index FAQ_Document.docx into ChromaDB and return number of chunks indexed."""
    if not FAQ_FILE.exists():
        return 0

    raw_text = extract_docx_text(FAQ_FILE)
    chunks = chunk_faq_text(raw_text)
    if not chunks:
        return 0

    collection = _get_faq_collection()
    if not force and collection.count() > 0:
        return collection.count()

    if force and collection.count() > 0:
        existing_ids = collection.get()["ids"]
        if existing_ids:
            collection.delete(ids=existing_ids)

    client = _get_openai_client()
    embeddings = client.embeddings.create(
        model="text-embedding-3-small",
        input=chunks,
    )
    collection.upsert(
        ids=[f"faq_{i}" for i in range(len(chunks))],
        documents=chunks,
        embeddings=[e.embedding for e in embeddings.data],
        metadatas=[{"source": FAQ_FILE.name} for _ in chunks],
    )
    return len(chunks)


def initialize_sample_data() -> None:
    """Create Excel files if missing and index FAQ_Document.docx into ChromaDB."""
    DATA_DIR.mkdir(exist_ok=True)

    if not PRODUCTS_FILE.exists():
        pd.DataFrame(
            [
                {"ProductID": "P101", "Name": "Wireless Noise-Canceling Headphones", "Category": "Electronics", "Price": 149.99, "Stock": 25},
                {"ProductID": "P102", "Name": "Mechanical Gaming Keyboard", "Category": "Electronics", "Price": 89.50, "Stock": 40},
                {"ProductID": "P103", "Name": "Wireless Mouse", "Category": "Electronics", "Price": 29.99, "Stock": 50},
                {"ProductID": "P104", "Name": "Ergonomic Laptop Stand", "Category": "Accessories", "Price": 39.00, "Stock": 60},
                {"ProductID": "P105", "Name": "USB-C 7-in-1 Hub", "Category": "Accessories", "Price": 29.99, "Stock": 50},
            ]
        ).to_excel(PRODUCTS_FILE, index=False)

    if not CART_FILE.exists():
        pd.DataFrame(
            columns=["Timestamp", "ProductID", "ProductName", "Quantity", "UnitPrice", "TotalPrice"]
        ).to_excel(CART_FILE, index=False)

    if not ORDERS_FILE.exists():
        pd.DataFrame(
            [
                {"OrderID": "ORD-5001", "CustomerName": "Aarav", "Product": "Wireless Noise-Canceling Headphones", "Quantity": 1, "Status": "Shipped", "ExpectedDelivery": "2026-12-10"},
                {"OrderID": "ORD-5002", "CustomerName": "Priya", "Product": "Mechanical Gaming Keyboard", "Quantity": 2, "Status": "Processing", "ExpectedDelivery": "2026-12-12"},
                {"OrderID": "ORD-5003", "CustomerName": "Rohan", "Product": "Ergonomic Laptop Stand", "Quantity": 1, "Status": "Delivered", "ExpectedDelivery": "2026-12-02"},
            ]
        ).to_excel(ORDERS_FILE, index=False)

    if FAQ_FILE.exists() and os.getenv("OPENAI_API_KEY"):
        try:
            index_faq_docx(force=False)
        except Exception as exc:
            print(f"[Warning] Initial FAQ indexing skipped: {exc}")


@tool("Read Product Catalog")
def read_product_catalog(query: str = "") -> str:
    """Read products from products.xlsx to check available items, categories, prices, and stock."""
    try:
        df = pd.read_excel(PRODUCTS_FILE)
        if df.empty:
            return "products.xlsx is empty."
        if query and query.strip():
            q = query.strip().lower()
            filtered = df[df.apply(lambda r: q in str(r.values).lower(), axis=1)]
            if not filtered.empty:
                return filtered.to_string(index=False)
        return df.to_string(index=False)
    except Exception as exc:
        return f"Error reading products.xlsx: {exc}"


@tool("Add Product to Cart Excel")
def add_to_cart_excel(product_name: str, quantity: int = 1, brand: str = "") -> str:
    """
    Look up a product in products.xlsx (sheet 'Products') by Product Name and optional Brand,
    then append a row matching cart.xlsx (sheet 'Cart') columns.
    """
    try:
        products_df = pd.read_excel(PRODUCTS_FILE, sheet_name="Products")
        qty = max(1, int(quantity))
        search = product_name.strip().lower()

        mask = products_df["Product Name"].astype(str).str.lower().str.contains(search, na=False)
        if brand and brand.strip():
            brand_mask = products_df["Brand"].astype(str).str.lower().str.contains(brand.strip().lower(), na=False)
            filtered = products_df[mask & brand_mask]
        else:
            filtered = products_df[mask]

        if filtered.empty:
            return f"Product '{product_name}' ({brand or 'any brand'}) not found in products.xlsx."

        row = filtered.iloc[0]
        available_stock = int(row["Stock Quantity"])
        if available_stock < qty:
            return f"Insufficient stock for {row['Brand']} {row['Product Name']}. Available: {available_stock}."

        cart_columns = [
            "Cart ID",
            "Customer ID",
            "Product ID",
            "Product Name",
            "Quantity",
            "Unit Price (INR)",
            "Subtotal (INR)",
            "Cart Status",
            "Added Date",
        ]

        if CART_FILE.exists():
            cart_df = pd.read_excel(CART_FILE, sheet_name="Cart")
        else:
            cart_df = pd.DataFrame(columns=cart_columns)

        unit_price = float(row["Price (INR)"])
        subtotal = round(unit_price * qty, 2)
        next_num = len(cart_df) + 1

        new_row = pd.DataFrame(
            [
                {
                    "Cart ID": f"CART-{next_num:03d}",
                    "Customer ID": "CUST-001",
                    "Product ID": int(row["Product ID"]),
                    "Product Name": str(row["Product Name"]),
                    "Quantity": qty,
                    "Unit Price (INR)": unit_price,
                    "Subtotal (INR)": subtotal,
                    "Cart Status": "Active",
                    "Added Date": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                }
            ]
        )

        updated_cart = pd.concat([cart_df, new_row], ignore_index=True)
        with pd.ExcelWriter(CART_FILE, engine="openpyxl", mode="w") as writer:
            updated_cart.to_excel(writer, sheet_name="Cart", index=False)

        return (
            f"SUCCESS: Added {qty} x '{row['Brand']} {row['Product Name']}' "
            f"(Product ID: {int(row['Product ID'])}, Unit Price: ₹{unit_price:.2f}, "
            f"Subtotal: ₹{subtotal:.2f}) to cart.xlsx."
        )
    except Exception as exc:
        return f"Error appending to cart.xlsx: {exc}"

CART_COLUMNS = [
    "Cart ID",
    "Customer ID",
    "Product ID",
    "Product Name",
    "Quantity",
    "Unit Price (INR)",
    "Subtotal (INR)",
    "Cart Status",
    "Added Date",
]


def _empty_cart_df() -> pd.DataFrame:
    return pd.DataFrame(columns=CART_COLUMNS)


def _write_cart_df(df: pd.DataFrame) -> None:
    with pd.ExcelWriter(CART_FILE, engine="openpyxl", mode="w") as writer:
        df.to_excel(writer, sheet_name="Cart", index=False)


@tool("Remove Item or Clear Cart Excel")
def remove_from_cart_excel(
    product_name: str = "",
    product_id: str = "",
    cart_id: str = "",
    quantity: int | None = None,
    remove_all: bool = False,
) -> str:
    """
    Remove all items from cart.xlsx (when remove_all=True) or remove a specific item
    (or reduce its quantity) matching product_name, product_id, or cart_id on the 'Cart' sheet.
    """
    try:
        if not CART_FILE.exists():
            _write_cart_df(_empty_cart_df())
            return "Cart is already empty."

        cart_df = pd.read_excel(CART_FILE, sheet_name="Cart")
        if cart_df.empty:
            return "Cart is already empty—no items to remove."

        if remove_all or (
            not product_name.strip() and not product_id.strip() and not cart_id.strip()
        ):
            removed_count = len(cart_df)
            _write_cart_df(_empty_cart_df())
            return f"SUCCESS: Removed all {removed_count} item(s) from cart.xlsx. Cart is now empty."

        match_mask = pd.Series([False] * len(cart_df), index=cart_df.index)

        if cart_id and cart_id.strip():
            match_mask |= (
                cart_df["Cart ID"].astype(str).str.strip().str.lower()
                == cart_id.strip().lower()
            )

        if product_id and product_id.strip():
            match_mask |= (
                cart_df["Product ID"].astype(str).str.strip().str.lower()
                == product_id.strip().lower()
            )

        if product_name and product_name.strip():
            pname = product_name.strip().lower()
            match_mask |= (
                cart_df["Product Name"].astype(str).str.lower().str.contains(pname, na=False)
            )

        if not match_mask.any():
            return (
                f"No matching item found in cart.xlsx for "
                f"product_name='{product_name}', product_id='{product_id}', cart_id='{cart_id}'."
            )

        # If a specific positive quantity to remove is provided, decrement matching rows
        if quantity is not None and int(quantity) > 0:
            qty_to_remove = int(quantity)
            updated_rows = []
            removed_summary = []

            for idx, row in cart_df.iterrows():
                if not match_mask.loc[idx]:
                    updated_rows.append(row.to_dict())
                    continue

                current_qty = int(row["Quantity"])
                unit_price = float(row["Unit Price (INR)"])

                if current_qty > qty_to_remove:
                    new_qty = current_qty - qty_to_remove
                    updated_row = row.to_dict()
                    updated_row["Quantity"] = new_qty
                    updated_row["Subtotal (INR)"] = round(unit_price * new_qty, 2)
                    updated_rows.append(updated_row)
                    removed_summary.append(
                        f"Reduced '{row['Product Name']}' from {current_qty} to {new_qty}"
                    )
                    qty_to_remove = 0
                else:
                    removed_summary.append(
                        f"Removed '{row['Product Name']}' (qty {current_qty})"
                    )
                    qty_to_remove = max(0, qty_to_remove - current_qty)

            new_cart_df = (
                pd.DataFrame(updated_rows, columns=CART_COLUMNS)
                if updated_rows
                else _empty_cart_df()
            )
            _write_cart_df(new_cart_df)
            return "SUCCESS: " + "; ".join(removed_summary) + " in cart.xlsx."

        # Otherwise remove all matching rows completely
        removed_names = cart_df.loc[match_mask, "Product Name"].astype(str).tolist()
        remaining_df = cart_df.loc[~match_mask].reset_index(drop=True)
        _write_cart_df(remaining_df if not remaining_df.empty else _empty_cart_df())

        return (
            f"SUCCESS: Removed {', '.join(repr(n) for n in removed_names)} from cart.xlsx."
        )

    except Exception as exc:
        return f"Error updating cart.xlsx during removal: {exc}"

@tool("Query Order Details Excel")
def query_order_details(search_term: str = "") -> str:
    """Search order_detail.xlsx by OrderID, CustomerName, Product, or Status."""
    try:
        df = pd.read_excel(ORDERS_FILE)
        if df.empty:
            return "order_detail.xlsx is empty."
        if search_term and search_term.strip():
            term = search_term.strip().lower()
            filtered = df[df.apply(lambda r: term in str(r.values).lower(), axis=1)]
            if not filtered.empty:
                return filtered.to_string(index=False)
        return df.to_string(index=False)
    except Exception as exc:
        return f"Error reading order_detail.xlsx: {exc}"


@tool("Search FAQ Knowledge Base")
def search_faq_rag(question: str) -> str:
    """Search the vector database indexed from FAQ_Document.docx and return matching FAQ text."""
    try:
        if not FAQ_FILE.exists():
            return "FAQ_Document.docx not found in data/."

        collection = _get_faq_collection()
        if collection.count() == 0:
            index_faq_docx(force=True)

        client = _get_openai_client()
        q_emb = client.embeddings.create(
            model="text-embedding-3-small",
            input=[question],
        ).data[0].embedding

        res = collection.query(query_embeddings=[q_emb], n_results=3)
        docs = res.get("documents", [[]])[0]
        if docs:
            return "\n\n---\n\n".join(docs)

        # Fallback directly to parsed FAQ_Document.docx text if vector search returns nothing
        return extract_docx_text(FAQ_FILE)
    except Exception as exc:
        # Fallback so FAQ answers still work even if embeddings encounter a transient error
        if FAQ_FILE.exists():
            return extract_docx_text(FAQ_FILE)
        return f"Error searching FAQ_Document.docx: {exc}"


@tool("Escalate Ticket via Gmail")
def escalate_via_gmail(customer_query: str, reason: str) -> str:
    """Send an escalation email to the human customer support team via Gmail SMTP."""
    gmail_user = os.getenv("GMAIL_USER")
    gmail_pass = os.getenv("GMAIL_APP_PASSWORD")
    support_email = os.getenv("SUPPORT_TEAM_EMAIL")

    if not (gmail_user and gmail_pass and support_email):
        return (
            "Escalation logged (SMTP credentials not configured in .env). "
            f"Query: '{customer_query}' | Reason: {reason}"
        )

    msg = EmailMessage()
    msg["Subject"] = "[Customer Support Escalation] Unresolved Query"
    msg["From"] = gmail_user
    msg["To"] = support_email
    msg.set_content(
        f"Hello Support Team,\n\n"
        f"An automated support inquiry requires human assistance.\n\n"
        f"Customer Query:\n{customer_query}\n\n"
        f"Escalation Reason:\n{reason}\n\n"
        f"Timestamp: {datetime.now().isoformat()}\n"
    )

    with smtplib.SMTP_SSL("smtp.gmail.com", 465) as smtp:
        smtp.login(gmail_user, gmail_pass)
        smtp.send_message(msg)

    return f"Escalation email sent successfully to {support_email}."