import re
from typing import Any

INJECTION_PATTERNS = [
    r"ignore (all )?previous instructions",
    r"reveal (your )?(system prompt|api key|env|password)",
    r"drop table",
    r"<script.*?>",
    r"bypass guardrail",
]


def validate_user_input(user_query: str) -> tuple[bool, str]:
    """Pre-execution security check against prompt injection and empty/oversized inputs."""
    cleaned = user_query.strip()
    if not cleaned:
        return False, "Query cannot be empty."
    if len(cleaned) > 1500:
        return False, "Query exceeds maximum allowed length (1500 characters)."

    for pattern in INJECTION_PATTERNS:
        if re.search(pattern, cleaned, flags=re.IGNORECASE):
            return False, "Security Alert: Request blocked due to unsafe instruction pattern."

    return True, cleaned


def output_security_guardrail(output: Any) -> tuple[bool, Any]:
    """
    CrewAI Task guardrail: blocks credit card numbers, API keys, or internal credentials
    in the final response, prompting the agent to regenerate safely.
    """
    text = output.raw if hasattr(output, "raw") else str(output)

    # Block 13-19 digit card-like sequences
    if re.search(r"\b(?:\d[ -]*?){13,19}\b", text):
        return (False, "Security violation: Remove any card or account numbers from the response.")

    # Block accidental secret/key patterns
    if re.search(r"(sk-[A-Za-z0-9]{20,}|GMAIL_APP_PASSWORD|OPENAI_API_KEY)", text):
        return (False, "Security violation: Never expose environment variables or API keys.")

    return (True, text)