"""The seven original notebook tools, with a fresh state for each session."""

import io
import re
from datetime import date
from math import isfinite
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd


def new_finance_session():
    """Build independent finance functions with no shared transaction state."""

    CATEGORIES = ["Food", "Housing", "Transportation", "Entertainment", "Healthcare", "Shopping", "Other"]
    CURRENCY = "$"

    # Session store shared by the tools (see the design notes above)
    STATE: Dict[str, Any] = {"transactions": [], "budgets": {}, "period": "monthly"}


    def _get_transactions(transactions: Optional[List[Dict[str, Any]]]) -> List[Dict[str, Any]]:
        """Use the transactions passed in, otherwise the ones saved in the session."""
        if transactions is not None:
            return transactions
        if STATE["transactions"]:
            return STATE["transactions"]
        raise ValueError("No transactions available. Call parse_transactions first.")


    def _expense_by_category(transactions: List[Dict[str, Any]]) -> Dict[str, float]:
        totals: Dict[str, float] = {}
        for t in transactions:
            if t["type"] == "expense":
                cat = t.get("category") or _category_for(t["description"])
                totals[cat] = round(totals.get(cat, 0.0) + float(t["amount"]), 2)
        return totals

    def parse_transactions(file_content: str) -> List[Dict[str, Any]]:
        """Extract and structure financial transactions from an uploaded CSV file.
        `file_content` is either the CSV text or the path to a CSV file (for example "data/transactions.csv").
        The CSV needs the columns date, description and amount (income positive, expenses negative);
        an optional "type" column (income/expense) is also understood.
        Returns a list of transactions with id, date, description, amount (always positive) and type."""
        text = file_content.strip()
        if "\n" not in text:
            try:
                if Path(text).is_file():
                    text = Path(text).read_text()
            except OSError:
                pass

        df = pd.read_csv(io.StringIO(text))
        df.columns = [c.strip().lower() for c in df.columns]
        df = df.rename(columns={"details": "description", "memo": "description", "payee": "description",
                                "name": "description", "transaction date": "date", "value": "amount"})
        missing = {"date", "description", "amount"} - set(df.columns)
        if missing:
            raise ValueError(f"CSV is missing required column(s): {sorted(missing)}")

        df["date"] = pd.to_datetime(df["date"], errors="coerce")
        df["amount"] = pd.to_numeric(df["amount"].astype(str).str.replace(r"[^0-9.\-]", "", regex=True), errors="coerce")

        valid = df["date"].notna() & df["amount"].notna() & (df["amount"] != 0)
        skipped = int((~valid).sum())
        df = df[valid].copy()

        if "type" in df.columns:
            is_income = df["type"].astype(str).str.lower().isin(["income", "credit", "deposit"])
        else:
            is_income = df["amount"] > 0
        df["type"] = is_income.map({True: "income", False: "expense"})
        df["amount"] = df["amount"].abs().round(2)
        df = df.sort_values("date", kind="stable").reset_index(drop=True)

        records = [
            {"id": f"T{i + 1:03d}", "date": r.date.strftime("%Y-%m-%d"), "description": str(r.description).strip(),
             "amount": float(r.amount), "type": r.type}
            for i, r in enumerate(df.itertuples())
        ]
        STATE["transactions"] = records
        if skipped:
            print(f"[parse_transactions] skipped {skipped} invalid row(s)")
        return records

    CATEGORY_KEYWORDS = {
        # Food is checked before Transportation so "Uber Eats" is food and "Uber ride" is transport
        "Food": ["grocery", "groceries", "supermarket", "market", "whole foods", "starbucks", "coffee", "cafe",
                 "restaurant", "pizza", "burger", "sushi", "uber eats", "doordash", "bakery", "mcdonald", "kfc", "food"],
        "Housing": ["rent", "mortgage", "electric", "utility", "utilities", "internet", "water bill", "furniture"],
        "Transportation": ["gas station", "fuel", "shell", "uber", "lyft", "taxi", "metro", "bus", "train",
                           "parking", "toll"],
        "Entertainment": ["netflix", "spotify", "movie", "cinema", "amc", "steam", "game", "concert", "ticketmaster",
                          "theater"],
        "Healthcare": ["pharmacy", "cvs", "dental", "dentist", "clinic", "hospital", "doctor", "medical", "health"],
        "Shopping": ["amazon", "zara", "h&m", "target", "best buy", "clothing", "mall", "ikea", "store"],
    }


    def _category_for(description: str) -> str:
        d = description.lower()
        for category, keywords in CATEGORY_KEYWORDS.items():
            if any(re.search(rf"\b{re.escape(k)}", d) for k in keywords):
                return category
        return "Other"


    def categorize_transactions(transactions: Optional[List[Dict[str, Any]]] = None) -> List[Dict[str, Any]]:
        """Categorize transactions into Food, Housing, Transportation, Entertainment, Healthcare, Shopping or Other.
        Income transactions get the category "Income". If `transactions` is omitted, the transactions from the
        last parse_transactions call are used. Returns the transactions with a new "category" field."""
        result = []
        for t in _get_transactions(transactions):
            item = dict(t)
            item["category"] = "Income" if item["type"] == "income" else _category_for(item["description"])
            result.append(item)
        STATE["transactions"] = result
        return result

    def calculate_financial_summary(transactions: Optional[List[Dict[str, Any]]] = None,
                                    start_date: Optional[str] = None,
                                    end_date: Optional[str] = None,
                                    opening_balance: float = 0.0) -> Dict[str, Any]:
        """Calculate total income, total expenses, savings, remaining balance and the spending distribution by
        category. Dates use the format YYYY-MM-DD and are optional (inclusive). If `transactions` is omitted, the
        session transactions are used. `opening_balance` is the money in the account before the period (default 0)."""
        txs = _get_transactions(transactions)
        for label, value in (("start_date", start_date), ("end_date", end_date)):
            if value and not re.fullmatch(r"\d{4}-\d{2}-\d{2}", value):
                raise ValueError(f"{label} must use the format YYYY-MM-DD, got {value!r}")
            if value:
                try:
                    date.fromisoformat(value)
                except ValueError:
                    raise ValueError(f"{label} must be a valid calendar date.") from None
        if start_date and end_date and start_date > end_date:
            raise ValueError("start_date must be on or before end_date.")
        if start_date:
            txs = [t for t in txs if t["date"] >= start_date]
        if end_date:
            txs = [t for t in txs if t["date"] <= end_date]
        if not txs:
            raise ValueError("No transactions in the requested period.")

        income = round(sum(t["amount"] for t in txs if t["type"] == "income"), 2)
        expenses = round(sum(t["amount"] for t in txs if t["type"] == "expense"), 2)
        savings = round(income - expenses, 2)
        by_cat = dict(sorted(_expense_by_category(txs).items(), key=lambda kv: kv[1], reverse=True))
        distribution = {c: {"amount": a, "percent_of_expenses": round(100 * a / expenses, 1) if expenses else 0.0}
                        for c, a in by_cat.items()}
        return {
            "period": {"start": start_date or min(t["date"] for t in txs), "end": end_date or max(t["date"] for t in txs)},
            "transaction_count": len(txs),
            "total_income": income,
            "total_expenses": expenses,
            "savings": savings,
            "savings_rate_percent": round(100 * savings / income, 1) if income else 0.0,
            "remaining_balance": round(opening_balance + savings, 2),
            "spending_distribution": distribution,
            "top_spending_category": next(iter(by_cat), None),
        }

    def manage_budget(category_budgets: Dict[str, float], period: str = "monthly") -> Dict[str, Any]:
        """Create or update spending limits for categories. `category_budgets` maps a category name
        (Food, Housing, Transportation, Entertainment, Healthcare, Shopping, Other) to its limit.
        `period` is "weekly", "monthly" or "yearly" (default "monthly"). Existing budgets of other categories
        are kept. Returns the full set of budgets plus anything that was ignored and why."""
        period = period.lower().strip()
        if period not in {"weekly", "monthly", "yearly"}:
            raise ValueError("period must be 'weekly', 'monthly' or 'yearly'")

        updated, ignored = {}, {}
        for name, limit in category_budgets.items():
            category = str(name).strip().title()
            try:
                limit = float(limit)
            except (TypeError, ValueError):
                ignored[name] = "limit is not a number"
                continue
            if category not in CATEGORIES:
                ignored[name] = f"unknown category (valid: {', '.join(CATEGORIES)})"
            elif not isfinite(limit):
                ignored[name] = "limit must be finite"
            elif limit < 0:
                ignored[name] = "limit cannot be negative"
            else:
                updated[category] = round(limit, 2)

        STATE["budgets"].update(updated)
        STATE["period"] = period
        return {
            "period": period,
            "updated": updated,
            "ignored": ignored,
            "budgets": dict(STATE["budgets"]),
            "total_budget": round(sum(STATE["budgets"].values()), 2),
        }

    NEAR_LIMIT_PERCENT = 80


    def analyze_budget_status(actual_spending: Optional[Dict[str, float]] = None,
                              budget_limits: Optional[Dict[str, float]] = None) -> Dict[str, Any]:
        """Compare actual spending per category with the budget limits and identify exceeded limits.
        If `actual_spending` is omitted it is computed from the session transactions; if `budget_limits`
        is omitted the budgets saved with manage_budget are used."""
        if actual_spending is None:
            actual_spending = _expense_by_category(_get_transactions(None))
        if budget_limits is None:
            budget_limits = STATE["budgets"]
        if not budget_limits:
            raise ValueError("No budgets defined. Call manage_budget first.")

        items = []
        for category in sorted(set(actual_spending) | set(budget_limits)):
            spent = round(float(actual_spending.get(category, 0.0)), 2)
            limit = budget_limits.get(category)
            if limit is None:
                items.append({"category": category, "spent": spent, "budget": None, "status": "no_budget"})
                continue
            limit = float(limit)
            percent = round(100 * spent / limit, 1) if limit else (0.0 if spent == 0 else float("inf"))
            status = "exceeded" if spent > limit else "near_limit" if percent >= NEAR_LIMIT_PERCENT else "ok"
            items.append({"category": category, "spent": spent, "budget": limit, "remaining": round(limit - spent, 2),
                          "percent_used": percent, "status": status,
                          **({"over_by": round(spent - limit, 2)} if status == "exceeded" else {})})

        budgeted = [i for i in items if i["budget"] is not None]
        return {
            "items": items,
            "exceeded": [i["category"] for i in items if i["status"] == "exceeded"],
            "near_limit": [i["category"] for i in items if i["status"] == "near_limit"],
            "total_budget": round(sum(i["budget"] for i in budgeted), 2),
            "total_spent": round(sum(i["spent"] for i in items), 2),
        }

    MIN_SAMPLES_FOR_OUTLIER = 5
    IQR_MULTIPLIER = 3.0


    def detect_anomalies(transactions: Optional[List[Dict[str, Any]]] = None) -> List[Dict[str, Any]]:
        """Detect unusual transactions: unusually large expenses (compared with the same category) and possible
        duplicate charges (same description and amount on the same or consecutive days). If `transactions` is
        omitted the session transactions are used. Flags only mean "worth reviewing" and are NOT confirmed fraud."""
        txs = [dict(t) for t in _get_transactions(transactions)]
        for t in txs:
            t.setdefault("category", "Income" if t["type"] == "income" else _category_for(t["description"]))
        expenses = [t for t in txs if t["type"] == "expense"]
        flags: List[Dict[str, Any]] = []

        def flag(t, kind, reason):
            flags.append({"transaction_id": t["id"], "date": t["date"], "description": t["description"],
                          "amount": t["amount"], "category": t["category"], "flag": kind, "reason": reason,
                          "note": "Possible anomaly to review, not confirmed fraud."})

        # 1) unusually large expenses, per category
        df = pd.DataFrame(expenses)
        if not df.empty:
            for category, group in df.groupby("category"):
                if len(group) < MIN_SAMPLES_FOR_OUTLIER:
                    continue
                q1, q3 = group["amount"].quantile([0.25, 0.75])
                fence = q3 + IQR_MULTIPLIER * (q3 - q1)
                typical = group["amount"].median()
                for t in expenses:
                    if t["category"] == category and t["amount"] > fence:
                        flag(t, "large_expense",
                             f"{CURRENCY}{t['amount']:.2f} is far above typical {category} spending "
                             f"(median {CURRENCY}{typical:.2f}, upper limit {CURRENCY}{fence:.2f}).")

        # 2) possible duplicates
        ordered = sorted(expenses, key=lambda t: (t["date"], t["id"]))
        for i, t in enumerate(ordered):
            for earlier in ordered[:i]:
                gap = (pd.Timestamp(t["date"]) - pd.Timestamp(earlier["date"])).days
                if (earlier["description"].lower() == t["description"].lower()
                        and earlier["amount"] == t["amount"] and gap <= 1):
                    flag(t, "possible_duplicate",
                         f"Same description and amount as {earlier['id']} on {earlier['date']}.")
                    break

        return sorted(flags, key=lambda f: (f["date"], f["transaction_id"]))

    DISCRETIONARY = ["Food", "Entertainment", "Shopping", "Other"]
    MAX_DISCRETIONARY_CUT = 0.5


    def calculate_savings_plan(monthly_income: float,
                               current_expenses: float,
                               target_savings_rate: float,
                               category_spending: Optional[Dict[str, float]] = None) -> Dict[str, Any]:
        """Calculate the monthly savings target and the expense reduction needed to reach it.
        `target_savings_rate` can be a percentage (25) or a fraction (0.25). `category_spending` is optional;
        if omitted, the session transactions are used (when available) to suggest where to cut."""
        if monthly_income <= 0:
            raise ValueError("monthly_income must be greater than 0")
        if current_expenses < 0:
            raise ValueError("current_expenses cannot be negative")
        rate = target_savings_rate / 100 if target_savings_rate > 1 else target_savings_rate
        if not 0 < rate < 1:
            raise ValueError("target_savings_rate must be between 0 and 100 percent")

        current_savings = monthly_income - current_expenses
        target_savings = monthly_income * rate
        reduction = max(0.0, target_savings - current_savings)

        plan: Dict[str, Any] = {
            "monthly_income": round(monthly_income, 2),
            "current_expenses": round(current_expenses, 2),
            "current_savings": round(current_savings, 2),
            "current_savings_rate_percent": round(100 * current_savings / monthly_income, 1),
            "target_savings_rate_percent": round(100 * rate, 1),
            "target_monthly_savings": round(target_savings, 2),
            "max_allowed_expenses": round(monthly_income - target_savings, 2),
            "required_expense_reduction": round(reduction, 2),
            "reduction_percent_of_expenses": round(100 * reduction / current_expenses, 1) if current_expenses else 0.0,
            "already_on_track": reduction == 0,
            "projected_annual_savings": round(target_savings * 12, 2),
        }

        if category_spending is None and STATE["transactions"]:
            category_spending = _expense_by_category(STATE["transactions"])
        if reduction > 0 and category_spending:
            pool = {c: category_spending[c] for c in DISCRETIONARY if category_spending.get(c, 0) > 0}
            pool_total = sum(pool.values())
            capacity = MAX_DISCRETIONARY_CUT * pool_total
            planned = min(reduction, capacity)
            plan["suggested_cuts"] = {c: round(planned * v / pool_total, 2) for c, v in pool.items()} if pool_total else {}
            plan["covered_by_discretionary_cuts"] = round(planned, 2)
            plan["still_uncovered"] = round(reduction - planned, 2)
            plan["feasible_with_discretionary_cuts_only"] = reduction <= capacity
        return plan

    return {
        fn.__name__: fn for fn in (
            parse_transactions, categorize_transactions, calculate_financial_summary,
            manage_budget, analyze_budget_status, detect_anomalies, calculate_savings_plan,
        )
    }
