"""Calculate financial figures and find quoted clauses in extracted PDF pages."""

import math
import re


def read_number(value, label, minimum=None):
    """Check that a value is a finite number and optionally apply a lower bound."""
    # JSON booleans count as integers in Python, so only accept actual numbers.
    if type(value) not in (int, float):
        raise ValueError(f"{label} must be a number.")
    try:
        finite = math.isfinite(value)
    except OverflowError:
        finite = False
    if not finite:
        raise ValueError(f"{label} must be a finite number.")
    if minimum is not None and value < minimum:
        raise ValueError(f"{label} must be at least {minimum}.")
    return value


def simple_interest(principal, annual_rate, years):
    """Return interest earned on the original principal, in the principal's currency."""
    principal = read_number(principal, "Principal", minimum=0)
    annual_rate = read_number(annual_rate, "Annual rate (%)", minimum=-100)
    years = read_number(years, "Years", minimum=0)
    # A rate of 5 means 5 percent. Simple interest never earns interest on itself.
    return principal * (annual_rate / 100) * years


def compound_interest(principal, annual_rate, years, periods_per_year):
    """Return interest earned when the balance compounds at regular intervals."""
    principal = read_number(principal, "Principal", minimum=0)
    annual_rate = read_number(annual_rate, "Annual rate (%)", minimum=-100)
    years = read_number(years, "Years", minimum=0)
    periods_per_year = read_number(periods_per_year, "Periods per year", minimum=1)
    if periods_per_year % 1 != 0:
        raise ValueError("Periods per year must be a whole number.")

    # Balance = principal times growth per period raised to the number of periods.
    growth = 1 + (annual_rate / 100) / periods_per_year
    if principal == 0:
        return 0.0
    return principal * growth ** (periods_per_year * years) - principal


def investment_return(initial_value, final_value):
    """Return total percentage gain or loss assuming no intermediate cash flows."""
    read_number(initial_value, "Initial value", minimum=0)
    read_number(final_value, "Final value", minimum=0)
    # Under the no-cash-flow assumption, investment return is the percent change in value.
    return percentage_change(initial_value, final_value)


def percentage_change(original_value, new_value):
    """Return the signed percent change relative to the original value."""
    read_number(original_value, "Original value")
    read_number(new_value, "New value")
    if original_value == 0:
        raise ValueError("Original value must be nonzero.")
    # Divide the difference by the starting value, then convert it into percent.
    return (new_value - original_value) / original_value * 100


def expense_ratio(annual_expenses, average_net_assets):
    """Return annual expenses as a percentage of average net assets."""
    read_number(annual_expenses, "Annual expenses", minimum=0)
    read_number(average_net_assets, "Average net assets", minimum=0)
    if average_net_assets == 0:
        raise ValueError("Average net assets must be positive.")
    # Both values should use the same currency. The result is an annual percentage.
    return annual_expenses / average_net_assets * 100


# Each entry defines an allowed Python function, exact inputs, and the displayed result unit.
CALCULATIONS = {
    "Simple interest": (simple_interest, ("principal", "annual_rate", "years"), "interest earned"),
    "Compound interest": (
        compound_interest, ("principal", "annual_rate", "years", "periods_per_year"), "interest earned"
    ),
    "Investment return": (investment_return, ("initial_value", "final_value"), "%"),
    "Percentage change": (percentage_change, ("original_value", "new_value"), "%"),
    "Expense ratio": (expense_ratio, ("annual_expenses", "average_net_assets"), "%"),
}


def calculate(operation, inputs):
    """Validate an allowed calculation and return its numeric result and unit."""
    if not isinstance(operation, str) or operation not in CALCULATIONS:
        raise ValueError("Choose a supported calculation.")
    function, fields, unit = CALCULATIONS[operation]
    if not isinstance(inputs, dict) or set(inputs) != set(fields):
        raise ValueError("Enter the required inputs: " + ", ".join(fields).replace("_", " ") + ".")

    # Only functions in the table can run. Each one checks the numeric inputs before arithmetic.
    try:
        result = function(**inputs)
    except OverflowError:
        raise ValueError("The result exceeds the supported numeric range.") from None
    return read_number(result, "Result"), unit


# The same pattern can identify a clause in the risk view and the comparison table.
LOCK_IN = (
    r"\b(?:lock[\s‑–-]?in|holding period|locked (?:in|for))\b"
    r"|\b(?:cannot withdraw|withdrawals? (?:are )?(?:prohibited|blocked)) for\b"
)
WITHDRAWAL = (
    r"\b(?:withdrawal|redemption|withdraw|redeem)s?\b.{0,100}"
    r"\b(?:restrict\w*|prohibit\w*|limit\w*|cannot|allowed|permitted|only|subject to|must)\b"
    r"|\b(?:restrict\w*|prohibit\w*|limit\w*|cannot|no|may not)\b.{0,50}"
    r"\b(?:withdraw|withdrawals?|redemptions?|redeem)\b"
)
EXIT_CHARGES = r"\b(?:exit|redemption|surrender|withdrawal|early withdrawal) (?:fees?|charges?|loads?|penalt\w+)\b"
MANAGEMENT = r"\b(?:management|advisory) (?:fees?|charges?)\b"
COMPARISON_FIELDS = {
    "Expense ratio": r"\b(?:expense ratios?|annual fund operating expenses|ongoing charges figure)\b",
    "Returns": r"\b(?:annualized returns?|total returns?|returns?|past performance|yield)\b",
    "Fees": r"\b(?:fees?|charges?|sales loads?)\b",
    "Lock-in period": LOCK_IN,
    "Withdrawal restrictions": WITHDRAWAL,
}
RISK_FIELDS = {
    "Lock-in period": LOCK_IN,
    "Withdrawal restrictions": WITHDRAWAL,
    "Exit charges": EXIT_CHARGES,
    "Penalties": r"\b(?:penalty|penalties)\b",
    "Management fees": MANAGEMENT,
    "Market risk": r"\b(?:market (?:risk|volatility|fluctuations?)|loss of principal|may lose value|capital at risk)\b",
    "Eligibility conditions": r"\b(?:eligib\w*|identity verification|minimum (?:age|investment)|accredited investor)\b",
}
PERCENT = r"(?<!\w)[+−-]?\d[\d,.]*\s*(?:%|percent\b|basis points\b)"
MONEY = r"(?:[$€£₹]\s*\d[\d,.]*|\b(?:INR|USD|EUR|GBP)\s*\d[\d,.]*|\b\d[\d,.]*\s*(?:INR|USD|EUR|GBP)\b)"
DURATION = r"\b(?:\d[\d,.]*|one|two|three|four|five|six|seven|eight|nine|ten|twelve)\s*-?\s*(?:business )?(?:days?|weeks?|months?|years?)\b"
ABSENCE = r"\b(?:none|nil|waived|zero|no)\b"
COMPARISON_VALUES = {
    "Expense ratio": f"{PERCENT}|{ABSENCE}",
    "Returns": PERCENT,
    "Fees": f"{PERCENT}|{MONEY}|{ABSENCE}",
    "Lock-in period": f"{DURATION}|{ABSENCE}",
}
MISSING = "Not found in document"


def find_clauses(pages, fields, required_values=None):
    """Return up to three quoted (page, excerpt) pairs per field from one document."""
    findings = {field: [] for field in fields}
    for page_number, text in enumerate(pages, start=1):
        # Read the original page text so headings, line breaks and nearby values remain available.
        parts = re.split(r"\n+|(?<=[.!?])\s+(?=[A-Z])", text)
        passages = [part.strip() for part in parts if part.strip()]
        for index, passage in enumerate(passages):
            for field, pattern in fields.items():
                if len(findings[field]) >= 3 or not re.search(pattern, passage, re.IGNORECASE):
                    continue

                # A number on the next line can belong to a table heading. Only join a short label
                # with a value-only line, and keep both in the quote for verification.
                excerpt = passage
                value_pattern = (required_values or {}).get(field)
                if value_pattern and not re.search(value_pattern, excerpt, re.IGNORECASE):
                    if index + 1 >= len(passages) or len(passage.split()) > 8:
                        continue
                    next_line = passages[index + 1]
                    if not re.fullmatch(value_pattern, next_line.rstrip("."), re.IGNORECASE):
                        continue
                    excerpt = passage + "\n" + next_line
                elif not value_pattern and len(passage.split()) < 4 and not re.search(
                    r"\d|:\s*\S|\b(?:no|none|restricted|prohibited|required|applies)\b", passage, re.IGNORECASE
                ):
                    continue  # A short heading alone gives the reader little evidence.

                found = (page_number, excerpt)
                if found not in findings[field]:
                    findings[field].append(found)
    return findings
