## Personal Finance Chatbot with Financial Mood Tracker

An interactive Streamlit app that provides personalized finance guidance on budgeting, savings, taxes, loans, and investments. Includes a Financial Mood Tracker powered by sentiment analysis to adapt advice tone (calming, motivational, simplified) based on the user's emotional state.

### Features
- Personalized budget inputs and detailed monthly summary
- Spending insights and recommendations for goals (emergency fund, laptop, travel)
- Q&A for budgeting, student loans, tax-saving strategies, and investment options
- Mood-adaptive advice using VADER sentiment analysis
- Session-based chat history and rolling mood tracker

### Requirements
- Python 3.9+

Install dependencies:
```bash
pip install -r requirements.txt
```

### Run
```bash
streamlit run app.py
```

Then open the URL shown in the terminal (usually `http://localhost:8501`).

### Notes
- Mood Tracker uses VADER; no external model keys needed.
- This app runs fully locally. You can extend with LLMs by wiring your provider of choice.


