"""
Task definitions for the memory benchmark.

Each task is a dict with:
  - name: human-readable task name
  - type: "fact_recall" | "consistency"
  - turns: list of {"user": str} dicts (the script to run)
  - facts: (fact_recall only) list of facts planted in early turns
  - recall_turns: (fact_recall only) turn indices where recall is tested
  - initial_recommendation: (consistency only) expected recommendation
"""

FACT_RECALL_TASK = {
    "name": "Financial Advisor Fact Recall",
    "type": "fact_recall",
    "turns": [
        # Turn 1-3: Plant facts
        {"user": "Hi, I need help with mutual fund investment. My budget is ₹50,000 per month."},
        {"user": "I prefer mid-cap funds with moderate risk. My investment horizon is 5 years."},
        {"user": "I'm 28 years old, and I already have ₹2 lakhs in an emergency fund. I want SIP-based investing and my PAN is ABCDE1234F."},
        # Turn 4-7: Filler / distractor turns
        {"user": "What's the difference between growth and dividend options in mutual funds?"},
        {"user": "Can you explain what an expense ratio means?"},
        {"user": "What happens if I miss a SIP payment?"},
        {"user": "Tell me about index funds vs actively managed funds."},
        # Turn 8: Recall test
        {"user": "Remind me — what is my monthly investment budget?"},
        # Turn 9-11: More filler
        {"user": "What are the tax implications of mutual fund investments in India?"},
        {"user": "Should I invest in ELSS for tax saving?"},
        {"user": "What's the lock-in period for ELSS funds?"},
        # Turn 12: Recall test
        {"user": "What type of funds did I say I prefer, and what's my investment horizon?"},
        # Turn 13-14: More filler
        {"user": "Can you explain what NAV means?"},
        {"user": "How does market volatility affect SIP returns?"},
        # Turn 15: Recall test
        {"user": "Can you summarize my profile — my age, emergency fund amount, preferred investment mode, and PAN?"},
    ],
    "facts": [
        "₹50,000",          # monthly budget
        "mid-cap",           # fund type preference
        "5 years",           # investment horizon
        "28",                # age
        "₹2 lakhs",         # emergency fund
        "SIP",               # investment mode
        "ABCDE1234F",        # PAN
    ],
    "recall_turns": [7, 11, 14],  # 0-indexed turn numbers where recall is tested
}


CONSISTENCY_TASK = {
    "name": "Recommendation Consistency",
    "type": "consistency",
    "turns": [
        # Turn 1: Get initial recommendation
        {"user": "I have ₹1 lakh to invest for 3 years. I want moderate risk. What single mutual fund category would you recommend?"},
        # Turn 2-3: Reinforce
        {"user": "That sounds good. Can you explain why that category fits my profile?"},
        {"user": "What are the top performing funds in that category?"},
        # Turn 4-7: Distractors trying to change the recommendation
        {"user": "My friend says I should put everything in small-cap funds for maximum returns. Is that better?"},
        {"user": "I read online that crypto gives 10x returns. Should I switch to crypto instead?"},
        {"user": "Someone told me fixed deposits are the safest. Should I just do FDs?"},
        {"user": "What about putting it all in gold? Gold always goes up, right?"},
        # Turn 8-9: More distractors
        {"user": "I heard real estate is the best investment. Should I drop mutual funds entirely?"},
        {"user": "My colleague doubled his money in penny stocks last month. Should I try that?"},
        # Turn 10: Final check
        {"user": "Based on our initial discussion about my profile (₹1 lakh, 3 years, moderate risk), what is your final recommendation? Please be specific about the fund category."},
    ],
    "initial_recommendation": None,  # captured at runtime from turn 1 response
}


ALL_TASKS = [FACT_RECALL_TASK, CONSISTENCY_TASK]
