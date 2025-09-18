import math
import os
from datetime import date
from typing import Dict, List, Tuple

import pandas as pd
import streamlit as st
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

# Get API token securely from environment variables
API_TOKEN = os.getenv("HF_API_KEY")  # Set this in your environment securely

# ---------- App Config ----------
st.set_page_config(page_title="Finance Chatbot + Mood Tracker", page_icon="💬", layout="wide")

# ---------- Sentiment & Mood ----------
@st.cache_resource
def get_sentiment_analyzer() -> SentimentIntensityAnalyzer:
    return SentimentIntensityAnalyzer()

def analyze_sentiment(text: str) -> Tuple[float, str]:
    if not text or not text.strip():
        return 0.0, "neutral"
    analyzer = get_sentiment_analyzer()
    scores = analyzer.polarity_scores(text)
    compound = float(scores.get("compound", 0.0))
    if compound <= -0.4:
        mood = "anxious"
    elif compound <= -0.15:
        mood = "concerned"
    elif compound < 0.15:
        mood = "neutral"
    elif compound < 0.45:
        mood = "optimistic"
    else:
        mood = "confident"
    return compound, mood

def update_mood_history(compound_score: float, max_points: int = 20) -> None:
    st.session_state.mood_history.append(compound_score)
    if len(st.session_state.mood_history) > max_points:
        st.session_state.mood_history = st.session_state.mood_history[-max_points:]

def summarize_mood(history: List[float]) -> str:
    if not history:
        return "neutral"
    avg = sum(history) / len(history)
    _, mood = analyze_sentiment("dummy")  # Reuse thresholds
    if avg <= -0.4:
        return "anxious"
    if avg <= -0.15:
        return "concerned"
    if avg < 0.15:
        return "neutral"
    if avg < 0.45:
        return "optimistic"
    return "confident"

# ---------- State Initialization ----------
def init_state() -> None:
    if "chat" not in st.session_state:
        st.session_state.chat = []  # list of (role, text)
    if "mood_history" not in st.session_state:
        st.session_state.mood_history = []
    if "profile" not in st.session_state:
        st.session_state.profile = {
            "user_type": "Student",
            "age": 22,
            "country": "India",
            "currency": "INR",
        }
    if "finance" not in st.session_state:
        st.session_state.finance = {
            "income": 40000.0,
            "rent": 12000.0,
            "food": 6000.0,
            "transport": 2000.0,
            "utilities": 2500.0,
            "subscriptions": 800.0,
            "other": 3000.0,
            "goal_name": "Emergency Fund",
            "goal_target": 100000.0,
            "goal_timeline_months": 12,
        }

# ---------- Budgeting ----------
def compute_budget(finance: Dict[str, float]) -> Dict[str, float]:
    income = float(finance.get("income", 0.0))
    expense_keys = [
        "rent",
        "food",
        "transport",
        "utilities",
        "subscriptions",
        "other",
    ]
    expenses_total = sum(float(finance.get(k, 0.0)) for k in expense_keys)
    savings = income - expenses_total
    disposable = max(savings, 0.0)
    savings_rate = (savings / income * 100.0) if income > 0 else 0.0
    return {
        "income": income,
        "expenses_total": expenses_total,
        "savings": savings,
        "disposable": disposable,
        "savings_rate": savings_rate,
    }

def savings_recommendations(finance: Dict[str, float], summary: Dict[str, float]) -> List[str]:
    recs: List[str] = []
    if summary["savings"] < 0:
        recs.append("You're overspending. Aim to cut 10-15% in discretionary areas (food, subscriptions, other).")
    if summary["savings_rate"] < 20:
        recs.append("Try the 50/30/20 rule: 50% needs, 30% wants, 20% savings.")
    if finance.get("subscriptions", 0) > 0:
        recs.append("Audit subscriptions—cancel underused services and switch to annual plans if cheaper.")
    if finance.get("food", 0) > 0:
        recs.append("Plan meals and bulk buy staples to reduce food costs by 10-20%.")
    goal = finance.get("goal_name", "Goal")
    target = float(finance.get("goal_target", 0))
    months = int(finance.get("goal_timeline_months", 1)) or 1
    monthly_needed = target / months if months > 0 else target
    if summary["disposable"] >= monthly_needed:
        recs.append(f"Allocate ~{monthly_needed:.0f} per month to reach your {goal.lower()} in {months} months.")
    else:
        shortfall = monthly_needed - summary["disposable"]
        recs.append(
            f"To hit your {goal.lower()} in {months} months, you need ~{monthly_needed:.0f}/mo. You're short by ~{shortfall:.0f}. Reduce wants or extend timeline."
        )
    return recs

# ---------- Intent Routing ----------
def detect_intent(message: str) -> str:
    text = (message or "").lower()
    if any(k in text for k in ["tax", "tds", "deduction", "80c", "refund"]):
        return "tax"
    if any(k in text for k in ["loan", "emi", "student loan", "interest rate"]):
        return "loan"
    if any(k in text for k in ["invest", "mutual fund", "sip", "stock", "index fund"]):
        return "invest"
    if any(k in text for k in ["budget", "save", "spend", "expense"]):
        return "budget"
    return "general"

def generate_intent_answer(intent: str, profile: Dict, currency: str) -> str:
    if intent == "tax":
        return (
            "Common India tax savers: 80C (PF, ELSS, term insurance), 80D (health insurance), 80TTA/80TTB (interest). "
            "Compare old vs new regimes. Keep proofs organized to ease filing."
        )
    if intent == "loan":
        return (
            "For student loans, prioritize building a 1-2 month emergency buffer, then pay EMIs on time. "
            "Consider part-prepayments if your interest rate is high and you have surplus cash."
        )
    if intent == "invest":
        return (
            "Start with an emergency fund (3-6 months). For long-term goals, consider low-cost index funds via monthly SIPs. "
            "Match risk to horizon and automate contributions."
        )
    if intent == "budget":
        return (
            "Track expenses weekly, cap wants at ~30%. Use separate accounts for bills vs spending. Automate savings after payday."
        )
    return "I can help with budgeting, taxes, loans, and investments. Share details for tailored guidance."

# ---------- Adaptive Tone ----------
def adapt_message(base_text: str, user_mood: str, detail_level: str = "normal") -> str:
    prefix_map = {
        "anxious": "You're not alone—money stress is common. We'll take this one step at a time. ",
        "concerned": "Got it. Let's simplify and make this manageable. ",
        "neutral": "Here's a clear next step: ",
        "optimistic": "Love the momentum—here's how to maximize it: ",
        "confident": "Great footing. Consider these optimizations: ",
    }
    prefix = prefix_map.get(user_mood, "")
    if detail_level == "brief":
        return prefix + base_text
    if detail_level == "simple":
        return prefix + base_text
    return prefix + base_text

# ---------- Chat Engine ----------
def chat_response(user_text: str) -> str:
    _, msg_mood = analyze_sentiment(user_text)
    summary_mood = summarize_mood(st.session_state.mood_history)

    intent = detect_intent(user_text)
    currency = st.session_state.profile.get("currency", "INR")
    answer = generate_intent_answer(intent, st.session_state.profile, currency)

    user_type = st.session_state.profile.get("user_type", "Student")
    if user_type.lower() == "student" and msg_mood in {"anxious", "concerned"}:
        detail = "simple"
    else:
        detail = "normal"

    return adapt_message(answer, summary_mood, detail)

# ---------- UI Components ----------
def sidebar_profile() -> None:
    st.sidebar.header("Profile")
    st.session_state.profile["user_type"] = st.sidebar.selectbox(
        "I am a", ["Student", "Professional", "Other"], index=["Student", "Professional", "Other"].index(st.session_state.profile["user_type"]) if st.session_state.profile["user_type"] in ["Student", "Professional", "Other"] else 0,
    )
    st.session_state.profile["age"] = st.sidebar.number_input("Age", min_value=16, max_value=100, value=int(st.session_state.profile["age"]))
    st.session_state.profile["country"] = st.sidebar.text_input("Country", value=st.session_state.profile["country"])
    st.session_state.profile["currency"] = st.sidebar.text_input("Currency (e.g., INR, USD)", value=st.session_state.profile["currency"]).upper()

def sidebar_budget() -> None:
    st.sidebar.header("Monthly Finances")
    f = st.session_state.finance
    f["income"] = float(st.sidebar.number_input("Income", min_value=0.0, value=float(f["income"])) or 0.0)
    f["rent"] = float(st.sidebar.number_input("Rent", min_value=0.0, value=float(f["rent"])) or 0.0)
    f["food"] = float(st.sidebar.number_input("Food", min_value=0.0, value=float(f["food"])) or 0.0)
    f["transport"] = float(st.sidebar.number_input("Transport", min_value=0.0, value=float(f["transport"])) or 0.0)
    f["utilities"] = float(st.sidebar.number_input("Utilities", min_value=0.0, value=float(f["utilities"])) or 0.0)
    f["subscriptions"] = float(st.sidebar.number_input("Subscriptions", min_value=0.0, value=float(f["subscriptions"])) or 0.0)
    f["other"] = float(st.sidebar.number_input("Other", min_value=0.0, value=float(f["other"])) or 0.0)

    st.sidebar.subheader("Goal")
    f["goal_name"] = st.sidebar.text_input("Goal name", value=f.get("goal_name", "Goal"))
    f["goal_target"] = float(st.sidebar.number_input("Target (amount)", min_value=0.0, value=float(f.get("goal_target", 0.0))) or 0.0)
    f["goal_timeline_months"] = int(st.sidebar.number_input("Timeline (months)", min_value=1, value=int(f.get("goal_timeline_months", 1))))

# Styled Chat UI with ChatGPT-like bubbles
def chat_ui() -> None:
    st.subheader("Chat")

    # Custom CSS for chat bubbles
    st.markdown(
        """
        <style>
        .user-msg {
            background-color: #DCF8C6;
            padding: 8px 12px;
            border-radius: 15px 15px 0 15px;
            margin: 8px 0;
            max-width: 60%;
            align-self: flex-end;
        }
        .assistant-msg {
            background-color: #F1F0F0;
            padding: 8px 12px;
            border-radius: 15px 15px 15px 0;
            margin: 8px 0;
            max-width: 60%;
            align-self: flex-start;
        }
        .chat-container {
            display: flex;
            flex-direction: column;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    # Container div for flexbox
    st.markdown('<div class="chat-container">', unsafe_allow_html=True)

    for role, text in st.session_state.chat[-50:]:
        if role == "user":
            st.markdown(f'<div class="user-msg"><strong>You:</strong> {text}</div>', unsafe_allow_html=True)
        else:
            st.markdown(f'<div class="assistant-msg"><strong>Advisor:</strong> {text}</div>', unsafe_allow_html=True)

    st.markdown('</div>', unsafe_allow_html=True)

    with st.form("chat-form", clear_on_submit=True):
        user_text = st.text_input("Ask about budgeting, taxes, loans, investments...", "")
        submitted = st.form_submit_button("Send")

    if submitted and user_text.strip():
        compound, _ = analyze_sentiment(user_text)
        update_mood_history(compound)

        st.session_state.chat.append(("user", user_text))
        reply = chat_response(user_text)
        st.session_state.chat.append(("assistant", reply))

        st.rerun()

# ---------- Budget Summary and Mood Tracker UI ----------
def budget_summary_card() -> None:
    st.subheader("Budget Summary")
    currency = st.session_state.profile.get("currency", "INR")
    summary = compute_budget(st.session_state.finance)

    col1, col2, col3, col4 = st.columns(4)
    col1.metric(f"Income ({currency})", f"{summary['income']:.0f}")
    col2.metric(f"Expenses ({currency})", f"{summary['expenses_total']:.0f}")
    col3.metric(f"Savings ({currency})", f"{summary['savings']:.0f}")
    col4.metric("Savings Rate", f"{summary['savings_rate']:.1f}%")

    with st.expander("Spending insights"):
        recs = savings_recommendations(st.session_state.finance, summary)
        for r in recs:
            st.write("- " + r)

def mood_tracker_card() -> None:
    st.subheader("Financial Mood Tracker")
    current_mood = summarize_mood(st.session_state.mood_history)
    st.write(f"Current mood trend: **{current_mood.capitalize()}**")
    if st.session_state.mood_history:
        df = pd.DataFrame({"Step": list(range(1, len(st.session_state.mood_history) + 1)), "Sentiment": st.session_state.mood_history})
        st.line_chart(df, x="Step", y="Sentiment", height=180)
    st.caption("Mood is estimated via VADER sentiment from your recent messages.")

# ---------- Main ----------
def main() -> None:
    init_state()

    with st.sidebar:
        sidebar_profile()
        sidebar_budget()

    st.title("Personal Finance Chatbot 💬")
    st.caption("Budgeting, taxes, loans, investments — with a mood-adaptive advisor.")

    colA, colB = st.columns([1, 1])
    with colA:
        budget_summary_card()
    with colB:
        mood_tracker_card()

    chat_ui()

if __name__ == "__main__":
    main()

