from crewai import Agent, Crew, Process, Task
from guardrails import output_security_guardrail
from tools import (
    add_to_cart_excel,
    escalate_via_gmail,
    query_order_details,
    read_product_catalog,
    remove_from_cart_excel,
    search_faq_rag,
)


def run_ecommerce_crew(user_query: str) -> str:
    cart_query_agent = Agent(
        role="Cart Query Agent",
        goal="Add products to cart.xlsx by calling 'Add Product to Cart Excel' with product_name and quantity.",
        backstory=(
            "You are responsible for adding items to the customer's cart. Always call "
            "'Read Product Catalog' and 'Add Product to Cart Excel' so cart.xlsx is actually modified."
        ),
        tools=[read_product_catalog, add_to_cart_excel, remove_from_cart_excel],
        allow_delegation=False,
        llm="gpt-4o-mini",
        verbose=True,
    )

    order_query_agent = Agent(
        role="Order Query Agent",
        goal="Check existing orders in order_detail.xlsx using 'Query Order Details Excel'.",
        backstory=(
            "You look up existing customer orders, statuses, and delivery dates using "
            "'Query Order Details Excel'."
        ),
        tools=[query_order_details],
        allow_delegation=False,
        llm="gpt-4o-mini",
        verbose=True,
    )

    faq_agent = Agent(
        role="FAQ Documents Handle Agent",
        goal="Answer FAQ and policy questions using 'Search FAQ Knowledge Base'.",
        backstory=(
            "You answer customer questions from FAQ_Document.docx by calling 'Search FAQ Knowledge Base' "
            "and summarizing the exact policy details found."
        ),
        tools=[search_faq_rag],
        allow_delegation=False,
        llm="gpt-4o-mini",
        verbose=True,
    )

    gmail_escalation_agent = Agent(
        role="Gmail Escalation Agent",
        goal="Escalate unresolved or custom issues to the support team using 'Escalate Ticket via Gmail'.",
        backstory=(
            "Whenever a query cannot be answered from products, orders, or FAQ_Document.docx, "
            "call 'Escalate Ticket via Gmail' and report the escalation."
        ),
        tools=[escalate_via_gmail],
        allow_delegation=False,
        llm="gpt-4o-mini",
        verbose=True,
    )

    order_agent = Agent(
        role="Order Agent",
        goal=(
            "Handle product catalog, add-to-cart, and order lookup requests. Delegate cart additions "
            "to 'Cart Query Agent', delegate existing order lookups to 'Order Query Agent', and use "
            "'Read Product Catalog' for product catalog questions."
        ),
        backstory=(
            "You manage all order and product catalog tasks. Always obtain and return the actual "
            "tool output rather than merely saying you forwarded the request."
        ),
        tools=[read_product_catalog, add_to_cart_excel, remove_from_cart_excel, query_order_details],
        allow_delegation=True,
        llm="gpt-4o-mini",
        verbose=True,
    )

    support_agent = Agent(
        role="Support Agent",
        goal=(
            "Handle FAQ and support escalation requests. Delegate FAQ questions to 'FAQ Documents Handle Agent' "
            "and escalations to 'Gmail Escalation Agent'."
        ),
        backstory=(
            "You manage support requests and ensure 'FAQ Documents Handle Agent' or 'Gmail Escalation Agent' "
            "executes its tool and returns a complete answer."
        ),
        tools=[search_faq_rag, escalate_via_gmail],
        allow_delegation=True,
        llm="gpt-4o-mini",
        verbose=True,
    )

    managing_agent = Agent(
        role="Managing Agent",
        goal=(
            "Route product/cart/order queries to 'Order Agent' and FAQ/escalation queries to "
            "'Support Agent', and return the final executed result."
        ),
        backstory=(
            "You are the top managing agent. Delegate to 'Order Agent' for products, cart, or orders, "
            "and to 'Support Agent' for FAQs or escalations. Return the final completed answer."
        ),
        allow_delegation=True,
        llm="gpt-4o-mini",
        verbose=True,
    )

    root_task = Task(
        description=(
            f"Customer Query: \"{user_query}\"\n\n"
            "Instructions:\n"
            "- If the query is about products, adding items to the cart, or checking orders -> route to 'Order Agent'.\n"
            "  * For adding to cart (e.g., 'add 2 wireless mouse to cart'), ensure 'Add Product to Cart Excel' is called.\n"
            "  * For product catalog/types questions, ensure 'Read Product Catalog' is called.\n"
            "  * For existing order status, ensure 'Query Order Details Excel' is called.\n"
            "- If the query is about store policies/FAQs -> route to 'Support Agent' -> 'FAQ Documents Handle Agent' ('Search FAQ Knowledge Base').\n"
            "- If the query cannot be resolved from those sources -> route to 'Support Agent' -> 'Gmail Escalation Agent' ('Escalate Ticket via Gmail').\n"
            "Return the actual tool result clearly in your response."
        ),
        expected_output="The complete answer or confirmation produced after executing the appropriate tool.",
        guardrail=output_security_guardrail,
        guardrail_max_retries=2,
    )

    crew = Crew(
        agents=[
            order_agent,
            support_agent,
            cart_query_agent,
            order_query_agent,
            faq_agent,
            gmail_escalation_agent,
        ],
        tasks=[root_task],
        manager_agent=managing_agent,
        process=Process.hierarchical,
        verbose=True,
    )

    result = crew.kickoff()
    return str(result)