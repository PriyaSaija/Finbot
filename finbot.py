import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import streamlit as st
from streamlit_option_menu import option_menu
import cohere
import yfinance as yf
from mftool import Mftool
import requests
from datetime import datetime, timedelta
import plotly.graph_objects as go
import plotly.express as px
from bs4 import BeautifulSoup
import json
import warnings

warnings.filterwarnings('ignore')

# ==================== INITIALIZATION ====================
try:
    co = cohere.Client("APIKEY")
except:
    co = None
    st.warning("Cohere API not configured. AI features limited.")
try:
    mf = Mftool()
except:
    mf = None
    st.warning("Mutual Fund data limited.")

st.set_page_config(
    page_title="FinBot",
    layout="wide",
    initial_sidebar_state="expanded"
)

if 'portfolio' not in st.session_state:
    st.session_state.portfolio = {
        'stocks': {},
        'mutual_funds': {},
        'fixed_deposits': {},
        'other': {}
    }
if 'user_profile' not in st.session_state:
    st.session_state.user_profile = {}
if 'chat_history' not in st.session_state:
    st.session_state.chat_history = []


# ==================== REAL-TIME DATA FUNCTIONS ====================
def get_stock_data(symbol, period='1mo'):
    try:
        stock = yf.Ticker(symbol)
        hist = stock.history(period=period)
        if hist.empty:
            return None
        info = stock.info
        return {
            'symbol': symbol,
            'name': info.get('longName', symbol),
            'current_price': hist['Close'].iloc[-1],
            'previous_close': hist['Close'].iloc[-2] if len(hist) > 1 else hist['Close'].iloc[-1],
            'change': hist['Close'].iloc[-1] - hist['Close'].iloc[-2] if len(hist) > 1 else 0,
            'change_pct': ((hist['Close'].iloc[-1] - hist['Close'].iloc[-2]) / hist['Close'].iloc[-2] * 100) if len(
                hist) > 1 else 0,
            'data': hist,
            'info': info,
            'currency': info.get('currency', 'INR')
        }
    except Exception as e:
        st.error(f"Error fetching {symbol}: {str(e)}")
        return None


def get_mutual_fund_data(code):
    try:
        if mf is None:
            return None
        scheme_details = mf.get_scheme_details(code)
        nav_data = mf.get_scheme_historical_nav(code)
        if nav_data:
            df_nav = pd.DataFrame(nav_data)
            df_nav['date'] = pd.to_datetime(df_nav['date'])
            df_nav['nav'] = pd.to_numeric(df_nav['nav'])
            return {
                'code': code,
                'name': scheme_details.get('scheme_name', 'Unknown'),
                'current_nav': df_nav['nav'].iloc[-1],
                'category': scheme_details.get('scheme_category', 'Unknown'),
                'historical_data': df_nav,
                'scheme_details': scheme_details
            }
        return None
    except Exception as e:
        st.error(f"Error fetching MF data: {str(e)}")
        return None


# ==================== CALCULATION FUNCTIONS ====================
def calculate_emi(principal, rate, tenure):
    r = rate / 12 / 100
    n = tenure * 12
    if r == 0:
        return principal / n
    emi = (principal * r * (1 + r) ** n) / ((1 + r) ** n - 1)
    return round(emi, 2)


def calculate_sip(monthly, rate, years):
    r = rate / 12 / 100
    n = years * 12
    if r == 0:
        return monthly * n
    fv = monthly * (((1 + r) ** n - 1) * (1 + r)) / r
    return round(fv, 2)


def calculate_future_value(present_value, rate, years, monthly_contribution=0):
    r = rate / 100
    fv = present_value * ((1 + r) ** years)
    if monthly_contribution > 0:
        monthly_r = rate / 12 / 100
        months = years * 12
        fv_contributions = monthly_contribution * (((1 + monthly_r) ** months - 1) / monthly_r)
        fv += fv_contributions
    return round(fv, 2)


def calculate_tax(gains, holding_period, asset_type='equity'):
    if asset_type == 'equity':
        if holding_period < 12:
            tax = gains * 0.15
        else:
            tax = max(0, (gains - 100000) * 0.10)
    else:
        if holding_period < 36:
            tax = gains * 0.30
        else:
            tax = gains * 0.20
    return round(tax, 2)


# ==================== AI FUNCTIONS ====================
def get_ai_advice(prompt, context=""):
    if co is None:
        return "AI features require Cohere API configuration."
    try:
        full_prompt = f"""
        You are a financial advisor for Indian students and young professionals.
        Context: {context}
        Guidelines:
        1. Explain in simple, clear language
        2. Provide actionable advice
        3. Include specific examples
        4. Mention risks and considerations
        5. Keep response concise but comprehensive
        User query: {prompt}
        """
        response = co.chat(message=full_prompt)
        return response.text
    except Exception as e:
        return f"Error getting AI advice: {str(e)}"


def compare_options(option1, option2, criteria):
    if co is None:
        return "AI comparison unavailable."
    prompt = f"""
    Compare these two financial options for a beginner:
    Option 1: {option1}
    Option 2: {option2}
    Comparison criteria: {criteria}
    Provide comparison in this format:
    **Option 1 Analysis:**
    - Advantages:
    - Disadvantages:
    - Best for:
    **Option 2 Analysis:**
    - Advantages:
    - Disadvantages:
    - Best for:
    **Recommendation:**
    - For beginners:
    - For experienced:
    - Risk level comparison:
    Keep it factual and educational.
    """
    response = co.chat(message=prompt)
    return response.text


def simplify_finance_text(text):
    if co is None:
        return text
    prompt = f"""
    Simplify this financial text for a complete beginner (age 18-25, no finance background):
    Original text: {text}
    Provide simplified version with:
    1. Simple language explanation
    2. Real-life analogy
    3. Key takeaway
    4. Common misconception to avoid
    Maximum 200 words.
    """
    response = co.chat(message=prompt)
    return response.text


def generate_real_life_example(concept):
    if co is None:
        return "AI examples unavailable."
    prompt = f"""
    Generate a real-life example for this financial concept: {concept}
    Requirements:
    1. Use Indian context (rupees, Indian scenarios)
    2. Make it relatable to students/young professionals
    3. Show practical application
    4. Include numbers and calculations
    5. Highlight learning point
    Example format:
    - Situation: [Describe scenario]
    - Decision: [What choice to make]
    - Calculation: [Show math]
    - Outcome: [Result]
    - Lesson: [Key learning]
    """
    response = co.chat(message=prompt)
    return response.text


def bust_myth(myth):
    if co is None:
        return "AI myth buster unavailable."
    prompt = f"""
    Bust this financial myth: {myth}
    Provide:
    1. Why people believe this myth
    2. The reality/facts
    3. Data/evidence
    4. Correct approach
    5. Simple analogy to understand
    Be factual but engaging.
    """
    response = co.chat(message=prompt)
    return response.text


# ==================== UI SETUP ====================
st.markdown("""
<style>
    .main-header { font-size: 2.8rem; color: #1a237e; font-weight: 600; margin-bottom: 1rem; }
    .section-header { font-size: 1.8rem; color: #283593; font-weight: 500; margin-top: 2rem; margin-bottom: 1rem; }
    .metric-card { background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); padding: 1.5rem; border-radius: 10px; color: white; }
    .info-box { background-color: #e3f2fd; border-left: 4px solid #2196f3; padding: 1rem; border-radius: 5px; margin: 1rem 0; }
    .warning-box { background-color: #fff3e0; border-left: 4px solid #ff9800; padding: 1rem; border-radius: 5px; margin: 1rem 0; }
    .pro-lock { background-color: #fff0; border: 2px dashed #ff9800; padding: 2rem; text-align: center; border-radius: 15px; margin: 2rem 0; }
</style>
""", unsafe_allow_html=True)

# ==================== SIDEBAR ====================
with st.sidebar:
    st.markdown("<h1 style='text-align: center;'>FinBot</h1>", unsafe_allow_html=True)

    selected = option_menu(
        "Navigation",
        ["Dashboard", "Stock Analysis", "IPO Tracker", "MF Research", "Portfolio", "AI Advisor", "Financial Tools"],
        icons=["speedometer2", "graph-up", "rocket-takeoff", "bank", "pie-chart", "robot", "calculator"],
        menu_icon="cast",
        default_index=0,
        styles={
            "container": {"padding": "5px"},
            "icon": {"font-size": "18px"},
            "nav-link": {"font-size": "16px", "text-align": "left", "margin": "0px", },
            "nav-link-selected": {"background-color": "#1a237e"},
        }
    )

    st.divider()
    st.subheader("Your Profile")
    with st.expander("Update Profile", expanded=False):
        age = st.number_input("Age", min_value=18, max_value=100, value=25)
        monthly_income = st.number_input("Monthly Income (₹)", min_value=0, value=30000, step=1000)
        monthly_expenses = st.number_input("Monthly Expenses (₹)", min_value=0, value=20000, step=1000)
        risk_tolerance = st.select_slider(
            "Risk Tolerance",
            options=["Very Conservative", "Conservative", "Moderate", "Aggressive", "Very Aggressive"],
            value="Moderate"
        )
        if st.button("Save Profile"):
            st.session_state.user_profile = {
                'age': age,
                'monthly_income': monthly_income,
                'monthly_expenses': monthly_expenses,
                'risk_tolerance': risk_tolerance,
                'savings': monthly_income - monthly_expenses
            }
            st.success("Profile saved!")

# ==================== MAIN PAGES ====================
if selected == "Dashboard":
    st.markdown("<h1 class='main-header'>FinBot Dashboard</h1>", unsafe_allow_html=True)

    if not st.session_state.user_profile:
        st.info("Please set up your profile in the sidebar to get personalized insights.")
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Monthly Income", "Set in profile")
        with col2:
            st.metric("Monthly Expenses", "Set in profile")
        with col3:
            st.metric("Monthly Savings", "Set in profile")
    else:
        profile = st.session_state.user_profile
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Monthly Income", f"₹{profile['monthly_income']:,}", "Updated")
        with col2:
            st.metric("Monthly Expenses", f"₹{profile['monthly_expenses']:,}",
                      f"{profile['monthly_expenses'] / profile['monthly_income'] * 100:.1f}% of income")
        with col3:
            savings = profile['monthly_income'] - profile['monthly_expenses']
            savings_rate = (savings / profile['monthly_income']) * 100
            st.metric("Monthly Savings", f"₹{savings:,}", f"{savings_rate:.1f}% rate")
        with col4:
            st.metric("Risk Profile", profile['risk_tolerance'], "Based on your selection")

        st.markdown("<h3 class='section-header'>Financial Health</h3>", unsafe_allow_html=True)
        col1, col2 = st.columns(2)
        with col1:
            emergency_target = profile['monthly_expenses'] * 6
            current_emergency = st.number_input("Current Emergency Fund (₹)", min_value=0,
                                                value=min(50000, emergency_target), step=5000)
            emergency_progress = min(100, (current_emergency / emergency_target) * 100)
            st.progress(emergency_progress / 100)
            st.caption(f"Emergency Fund: {emergency_progress:.1f}% complete (Target: ₹{emergency_target:,})")
            monthly_debt = st.number_input("Monthly Debt Payments (₹)", min_value=0, value=0, step=1000)
            if profile['monthly_income'] > 0:
                debt_ratio = (monthly_debt / profile['monthly_income']) * 100
                if debt_ratio > 40:
                    st.error(f"High Debt Ratio: {debt_ratio:.1f}% (Above 40% is risky)")
                else:
                    st.success(f"Healthy Debt Ratio: {debt_ratio:.1f}%")
        with col2:
            st.write("**Suggested Investment Allocation**")
            risk_allocation = {
                "Very Conservative": {"Equity": 20, "Debt": 60, "Cash": 20},
                "Conservative": {"Equity": 40, "Debt": 50, "Cash": 10},
                "Moderate": {"Equity": 60, "Debt": 35, "Cash": 5},
                "Aggressive": {"Equity": 80, "Debt": 15, "Cash": 5},
                "Very Aggressive": {"Equity": 90, "Debt": 10, "Cash": 0}
            }
            allocation = risk_allocation[profile['risk_tolerance']]
            fig, ax = plt.subplots()
            ax.pie(allocation.values(), labels=allocation.keys(), autopct='%1.1f%%')
            ax.set_title(f"Based on {profile['risk_tolerance']} profile")
            st.pyplot(fig)

        st.markdown("<h3 class='section-header'>Quick Insights</h3>", unsafe_allow_html=True)
        if co:
            with st.spinner("Generating personalized insights..."):
                insight_prompt = f"""
                User profile:
                - Age: {profile['age']}
                - Monthly Income: ₹{profile['monthly_income']}
                - Monthly Expenses: ₹{profile['monthly_expenses']}
                - Monthly Savings: ₹{savings}
                - Risk Tolerance: {profile['risk_tolerance']}
                Provide 3 actionable financial insights for this user.
                """
                insights = get_ai_advice(insight_prompt)
                st.markdown(insights)

elif selected == "Stock Analysis":
    st.markdown("<h1 class='main-header'>Stock Analysis</h1>", unsafe_allow_html=True)
    col1, col2 = st.columns([3, 1])
    with col1:
        stock_symbol = st.text_input("Enter Stock Symbol", placeholder="e.g., TCS.NS, RELIANCE.NS, AAPL")
    with col2:
        period = st.selectbox("Time Period", ["1d", "5d", "1mo", "3mo", "6mo", "1y", "2y", "5y"], index=2)

    if stock_symbol:
        with st.spinner(f"Fetching data for {stock_symbol}..."):
            stock_data = get_stock_data(stock_symbol, period)
            if stock_data:
                st.markdown(f"## {stock_data['name']} ({stock_data['symbol']})")
                col1, col2, col3, col4 = st.columns(4)
                with col1:
                    st.metric("Current Price", f"₹{stock_data['current_price']:.2f}",
                              f"{stock_data['change']:.2f} ({stock_data['change_pct']:.2f}%)")
                with col2:
                    info = stock_data['info']
                    market_cap = info.get('marketCap', 'N/A')
                    if isinstance(market_cap, (int, float)):
                        if market_cap >= 1e12:
                            cap_str = f"₹{market_cap / 1e12:.2f}T"
                        elif market_cap >= 1e9:
                            cap_str = f"₹{market_cap / 1e9:.2f}B"
                        else:
                            cap_str = f"₹{market_cap / 1e6:.2f}M"
                    else:
                        cap_str = "N/A"
                    st.metric("Market Cap", cap_str)
                with col3:
                    st.metric("P/E Ratio", f"{info.get('trailingPE', 'N/A'):.2f}" if isinstance(info.get('trailingPE'),
                                                                                                (int,
                                                                                                 float)) else info.get(
                        'trailingPE', 'N/A'))
                with col4:
                    dividend_yield = info.get('dividendYield', 'N/A')
                    st.metric("Dividend Yield", f"{dividend_yield * 100:.2f}%" if isinstance(dividend_yield, (
                        int, float)) else dividend_yield)

                st.subheader("Price Chart")
                fig = px.line(stock_data['data'], x=stock_data['data'].index, y='Close')
                fig.update_layout(xaxis_title="Date", yaxis_title="Price (₹)", hovermode="x unified")
                st.plotly_chart(fig, use_container_width=True)

                st.subheader("Company Information")
                info_cols = st.columns(2)
                with info_cols[0]:
                    st.write(f"**Sector:** {info.get('sector', 'N/A')}")
                    st.write(f"**Industry:** {info.get('industry', 'N/A')}")
                    st.write(f"**Country:** {info.get('country', 'N/A')}")
                    st.write(f"**Exchange:** {info.get('exchange', 'N/A')}")
                with info_cols[1]:
                    st.write(f"**Website:** {info.get('website', 'N/A')}")
                    st.write(f"**Employees:** {info.get('fullTimeEmployees', 'N/A')}")

                if co:
                    st.subheader("AI Analysis for Beginners")
                    with st.expander("Get AI Insights", expanded=True):
                        analysis_type = st.selectbox("Analysis Type",
                                                     ["Beginner Overview", "Investment Suitability", "Risk Analysis",
                                                      "Comparison Suggestion"])
                        if st.button("Generate Analysis"):
                            analysis_prompt = f"""
                            Analyze {stock_data['name']} ({stock_data['symbol']}) for a beginner investor.
                            Current Price: ₹{stock_data['current_price']:.2f}
                            Analysis Type: {analysis_type}
                            Provide analysis covering:
                            1. Company overview in simple terms
                            2. Investment suitability for beginners
                            3. Key strengths and risks
                            4. Suggested approach for first-time investors
                            5. Common mistakes to avoid
                            """
                            analysis = get_ai_advice(analysis_prompt)
                            st.markdown(analysis)

                st.subheader("Portfolio Management")
                col1, col2, col3 = st.columns(3)
                with col1:
                    quantity = st.number_input("Quantity", min_value=1, value=10)
                with col2:
                    buy_price = st.number_input("Buy Price (₹)", min_value=0.0, value=stock_data['current_price'])
                with col3:
                    purchase_date = st.date_input("Purchase Date", value=datetime.now())
                if st.button("Add to Portfolio"):
                    if 'stocks' not in st.session_state.portfolio:
                        st.session_state.portfolio['stocks'] = {}
                    st.session_state.portfolio['stocks'][stock_data['symbol']] = {
                        'name': stock_data['name'],
                        'quantity': quantity,
                        'buy_price': buy_price,
                        'current_price': stock_data['current_price'],
                        'purchase_date': purchase_date.isoformat(),
                        'value': quantity * stock_data['current_price']
                    }
                    st.success(f"Added {quantity} shares of {stock_data['name']} to portfolio!")
            else:
                st.error(
                    f"Could not fetch data for {stock_symbol}. This symbol may not be supported in the free version.")
                st.markdown("<div class='pro-lock'>", unsafe_allow_html=True)
                st.warning(
                    "**Advanced Stock Analysis (thousands of global symbols, deep fundamentals, alerts) is a Pro feature.**")
                st.info("Upgrade to Pro Pack for unlimited access!")
                if st.button("🔒 Upgrade to Pro Pack"):
                    st.info("Pro features launching soon — email support@finbot.in to join waitlist or inquire!")
                st.markdown("</div>", unsafe_allow_html=True)

    st.divider()
    st.subheader("Example Symbols")
    st.write("""
    **Indian Stocks (NSE):** TCS.NS, RELIANCE.NS, INFY.NS, HDFCBANK.NS
    **US Stocks:** AAPL, TSLA, GOOGL, MSFT
    **Note:** Add .NS for NSE, .BO for BSE. No suffix for US stocks.
    """)

elif selected == "IPO Tracker":
    st.markdown("<h1 class='main-header'>IPO Tracker & Analysis</h1>", unsafe_allow_html=True)

    st.subheader("Search IPO / Company")
    ipo_search = st.text_input("Enter IPO or Company Name",
                               placeholder="e.g., Aye Finance, Fractal Analytics, Grover Jewells")

    if ipo_search:
        st.info(f"Generating AI analysis for: **{ipo_search}**")

        if co and st.button(f"Analyze {ipo_search} IPO"):
            with st.spinner("Generating analysis..."):
                analysis_prompt = f"""
                Analyze this IPO/company for retail investors in India (current as of 2026):
                Name: {ipo_search}
                Cover realistically:
                1. Business overview
                2. Valuation thoughts
                3. Strengths & key risks
                4. Who should consider applying
                5. Who should avoid
                6. General GMP/subscription sentiment (if known)
                7. Comparison to similar past IPOs
                If limited public info, note that and give general advice.
                """
                analysis = get_ai_advice(analysis_prompt)
                st.markdown(analysis)
        else:
            st.info("Enter a company name and click Analyze to get AI-powered insights.")

        st.markdown("<div class='pro-lock'>", unsafe_allow_html=True)
        st.warning("**Live GMP, subscription status, full IPO calendar & alerts are Pro features.**")
        if st.button("🔒 Upgrade to Pro for Live IPO Data"):
            st.info("Contact support@finbot.in to upgrade or join Pro waitlist!")
        st.markdown("</div>", unsafe_allow_html=True)
    else:
        st.info("Type any recent/upcoming IPO name to get AI analysis.")

    st.divider()
    st.subheader("IPO Investment Guide")
    with st.expander("Understanding IPOs", expanded=False):
        st.markdown("""
        **What is an IPO?** When a private company first sells shares to the public.
        **Key Terms:** Price Band, Lot Size, GMP (Grey Market Premium), Listing Gains.
        **Beginner Tips:**
        1. Start with known/good companies
        2. Use ASBA via bank
        3. Limit to 5% of portfolio
        4. Think long-term, not just listing day profit
        """)

    st.subheader("IPO Investment Calculator")
    col1, col2 = st.columns(2)
    with col1:
        ipo_price = st.number_input("IPO Price (₹)", min_value=10, value=100, step=10)
        lot_size = st.number_input("Lot Size (shares)", min_value=1, value=10)
    with col2:
        num_lots = st.number_input("Number of Lots", min_value=1, value=1)
        expected_listing = st.number_input("Expected Listing Price (₹)", min_value=10, value=120, step=10)
    if st.button("Calculate Potential Returns"):
        investment = ipo_price * lot_size * num_lots
        listing_value = expected_listing * lot_size * num_lots
        profit = listing_value - investment
        return_pct = (profit / investment) * 100 if investment > 0 else 0
        col1, col2, col3 = st.columns(3)
        with col1: st.metric("Total Investment", f"₹{investment:,}")
        with col2: st.metric("Potential Profit", f"₹{profit:,}")
        with col3: st.metric("Potential Return", f"{return_pct:.1f}%")
        st.info("Note: Hypothetical — actual results depend on market.")

elif selected == "MF Research":
    st.markdown("<h1 class='main-header'>Mutual Fund Research (🔒 Pro Feature)</h1>", unsafe_allow_html=True)

    st.markdown("<div class='pro-lock'>", unsafe_allow_html=True)
    st.warning(
        "**Full Mutual Fund Research** – live NAV, advanced screener, star ratings, peer comparison, and portfolio integration – is exclusive to Pro Pack.")
    st.info("Free version has limited/no MF data due to API restrictions.")
    if st.button("🔒 Upgrade to Pro Pack for Full MF Access"):
        st.info("Pro features coming soon — email support@finbot.in to inquire or join waitlist!")
    st.markdown("</div>", unsafe_allow_html=True)

    # Limited fallback (manual entry only)
    st.subheader("Manual MF Entry (Limited)")
    mf_name = st.text_input("Mutual Fund Name (for manual tracking)")
    current_nav = st.number_input("Current NAV (₹)", min_value=0.0, value=100.0)
    category = st.selectbox("Category", ["Equity", "Debt", "Hybrid", "ELSS", "Others"])

    # Add to portfolio button for manual
    col1, col2 = st.columns(2)
    with col1:
        investment = st.number_input("Investment Amount (₹)", min_value=1000, value=5000, step=1000)
    with col2:
        sip_date = st.date_input("Start Date", value=datetime.now())
    if st.button("Add Manual MF to Portfolio"):
        mf_id = f"MF_{len(st.session_state.portfolio.get('mutual_funds', {})) + 1}"
        units = investment / current_nav if current_nav > 0 else 0
        if 'mutual_funds' not in st.session_state.portfolio:
            st.session_state.portfolio['mutual_funds'] = {}
        st.session_state.portfolio['mutual_funds'][mf_id] = {
            'name': mf_name,
            'investment': investment,
            'units': units,
            'current_nav': current_nav,
            'start_date': sip_date.isoformat(),
            'category': category
        }
        st.success(f"Added ₹{investment:,} in {mf_name} (manual)")

elif selected == "Portfolio":
    st.markdown("<h1 class='main-header'>Investment Portfolio</h1>", unsafe_allow_html=True)

    total_value = 0
    for asset_type, assets in st.session_state.portfolio.items():
        for details in assets.values():
            total_value += details.get('value', details.get('investment', 0))

    st.metric("Total Portfolio Value", f"₹{total_value:,}")

    # Investor Personality
    st.subheader("Your Investor Personality")
    equity_like_value = 0
    total = total_value
    if 'stocks' in st.session_state.portfolio:
        for details in st.session_state.portfolio['stocks'].values():
            equity_like_value += details.get('value', 0)

    if total > 0:
        equity_pct = (equity_like_value / total) * 100
        if equity_pct > 60:
            personality = "Aggressive Investor"
            desc = "High growth focus — comfortable with volatility"
        elif equity_pct > 30:
            personality = "Balanced Investor"
            desc = "Good mix of growth & stability"
        else:
            personality = "Conservative Investor"
            desc = "Safety first — prefers lower risk"

        st.metric("Investor Personality", personality)
        st.caption(desc)
        st.progress(equity_pct / 100)
        st.caption(f"Equity-like allocation ≈ {equity_pct:.1f}%")
    else:
        st.info("Add some investments to see your personality profile.")

    tab1, tab2, tab3 = st.tabs(["Holdings", "Performance", "Add Investment"])
    with tab1:
        if total_value == 0:
            st.info("Your portfolio is empty. Add investments to get started.")
        else:
            for asset_type, assets in st.session_state.portfolio.items():
                if assets:
                    st.subheader(asset_type.replace('_', ' ').title())
                    holdings_data = []
                    for symbol, details in assets.items():
                        row = {'Symbol': symbol}
                        row.update(details)
                        holdings_data.append(row)
                    df_holdings = pd.DataFrame(holdings_data)
                    st.dataframe(df_holdings, use_container_width=True)

    with tab2:
        if total_value == 0:
            st.info("No investments to analyze.")
        else:
            st.subheader("Portfolio Allocation")
            labels, values = [], []
            for asset_type, assets in st.session_state.portfolio.items():
                if assets:
                    type_value = sum(d.get('value', d.get('investment', 0)) for d in assets.values())
                    if type_value > 0:
                        labels.append(asset_type)
                        values.append(type_value)
            if values:
                fig = px.pie(values=values, names=labels, title="Portfolio Allocation")
                st.plotly_chart(fig, use_container_width=True)

                st.subheader("Performance Metrics")
                col1, col2, col3 = st.columns(3)
                with col1: st.metric("Estimated Annual Return", f"₹{(total_value * 0.10):,.0f}")
                with col2: st.metric("Risk Score", "50/100")
                with col3: st.metric("Diversification", f"{min(100, len(labels) * 20)}%")

    with tab3:
        st.subheader("Add New Investment")
        investment_type = st.selectbox("Investment Type", ["Stock", "Mutual Fund", "Fixed Deposit", "Other"])
        if investment_type == "Stock":
            col1, col2 = st.columns(2)
            with col1:
                symbol = st.text_input("Stock Symbol")
                quantity = st.number_input("Quantity", min_value=1, value=10)
            with col2:
                buy_price = st.number_input("Buy Price (₹)", min_value=0.0, value=100.0)
                purchase_date = st.date_input("Purchase Date")
            if st.button("Add Stock"):
                stock_data = get_stock_data(symbol, "1d")
                current_price = stock_data['current_price'] if stock_data else buy_price
                if 'stocks' not in st.session_state.portfolio:
                    st.session_state.portfolio['stocks'] = {}
                st.session_state.portfolio['stocks'][symbol] = {
                    'name': symbol,
                    'quantity': quantity,
                    'buy_price': buy_price,
                    'current_price': current_price,
                    'purchase_date': purchase_date.isoformat(),
                    'value': quantity * current_price
                }
                st.success(f"Added {quantity} shares of {symbol}")
        elif investment_type == "Mutual Fund":
            col1, col2 = st.columns(2)
            with col1:
                mf_name = st.text_input("Mutual Fund Name")
                investment = st.number_input("Investment Amount (₹)", min_value=1000, value=5000)
            with col2:
                nav = st.number_input("NAV at purchase", min_value=0.0, value=100.0)
                start_date = st.date_input("Start Date")
            if st.button("Add Mutual Fund"):
                if 'mutual_funds' not in st.session_state.portfolio:
                    st.session_state.portfolio['mutual_funds'] = {}
                mf_id = f"MF_{len(st.session_state.portfolio['mutual_funds']) + 1}"
                st.session_state.portfolio['mutual_funds'][mf_id] = {
                    'name': mf_name,
                    'investment': investment,
                    'units': investment / nav if nav > 0 else 0,
                    'nav': nav,
                    'start_date': start_date.isoformat()
                }
                st.success(f"Added ₹{investment:,} in {mf_name}")

        st.divider()
        if st.button("Export Portfolio to CSV"):
            all_data = []
            for asset_type, assets in st.session_state.portfolio.items():
                for symbol, details in assets.items():
                    row = {'Type': asset_type, 'Symbol': symbol}
                    row.update(details)
                    all_data.append(row)
            if all_data:
                df_portfolio = pd.DataFrame(all_data)
                csv = df_portfolio.to_csv(index=False)
                st.download_button("Download CSV", csv, "portfolio.csv", "text/csv")

elif selected == "AI Advisor":
    st.markdown("<h1 class='main-header'>AI Financial Advisor</h1>", unsafe_allow_html=True)
    if co is None:
        st.error("AI features require Cohere API configuration.")
        st.info("Please configure your API key to use AI features.")
    else:
        ai_tabs = st.tabs([
            "Investment Advice",
            "Learning Guide",
            "Option Comparison",
            "Saving Tips",
            "Goal Planning",
            "Income-Expense",
            "IPO Analysis",
            "News Summarizer",
            "Finance Simplifier",
            "Myth Buster"
        ])

        with ai_tabs[0]:  # Investment Advice
            st.subheader("AI Investment Advisor")

            context = st.text_area(
                "Your Financial Situation",
                placeholder="E.g., I'm 22, earning ₹30,000/month, want to start investing for long-term growth..."
            )

            question = st.text_input(
                "Your Investment Question",
                placeholder="E.g., What should I invest in? How much should I save?"
            )

            if st.button("Get AI Advice"):
                with st.spinner("Generating personalized advice..."):
                    prompt = f"""
                    User context: {context}

                    Question: {question}

                    Provide comprehensive investment advice covering:
                    1. Suitable asset allocation
                    2. Specific investment suggestions
                    3. Risk assessment
                    4. Step-by-step action plan
                    5. Common pitfalls to avoid
                    """

                    advice = get_ai_advice(prompt)
                    st.markdown(advice)

        with ai_tabs[1]:  # Learning Guide
            st.subheader("AI Learning Guide")

            background = st.text_input("Your Background", placeholder="E.g., Engineering student, no finance knowledge")
            learning_goal = st.text_input("Learning Goal",
                                          placeholder="E.g., Understand stock market, Learn about mutual funds")
            time_available = st.selectbox("Time Available", ["1 week", "1 month", "3 months", "6 months"])

            if st.button("Create Learning Path"):
                with st.spinner("Creating personalized learning path..."):
                    prompt = f"""
                    Create a finance learning path for:
                    Background: {background}
                    Goal: {learning_goal}
                    Time: {time_available}

                    Provide:
                    1. Week-by-week learning plan
                    2. Recommended resources (free/Indian)
                    3. Practical exercises
                    4. Progress milestones
                    5. Common mistakes to avoid
                    """

                    learning_path = get_ai_advice(prompt)
                    st.markdown(learning_path)

        with ai_tabs[2]:  # Option Comparison
            st.subheader("AI Option Comparison")

            col1, col2 = st.columns(2)
            with col1:
                option1 = st.text_input("Option 1", placeholder="E.g., SIP in Nifty 50 Index Fund")
            with col2:
                option2 = st.text_input("Option 2", placeholder="E.g., Fixed Deposit")

            criteria = st.multiselect(
                "Comparison Criteria",
                ["Returns", "Risk", "Liquidity", "Tax Efficiency", "Beginner Friendly", "Cost", "Time Commitment"],
                default=["Returns", "Risk", "Beginner Friendly"]
            )

            if st.button("Compare Options"):
                with st.spinner("Comparing options..."):
                    comparison = compare_options(option1, option2, ", ".join(criteria))
                    st.markdown(comparison)

        with ai_tabs[3]:  # Saving Tips
            st.subheader("AI Saving Tips")

            situation = st.text_area(
                "Your Spending Situation",
                placeholder="E.g., I spend too much on food delivery and entertainment..."
            )

            income = st.number_input("Monthly Income (₹)", min_value=0, value=30000)
            expenses = st.number_input("Monthly Expenses (₹)", min_value=0, value=25000)

            if st.button("Get Saving Tips"):
                with st.spinner("Generating saving tips..."):
                    prompt = f"""
                    Income: ₹{income}/month
                    Expenses: ₹{expenses}/month
                    Situation: {situation}

                    Provide actionable saving tips:
                    1. Immediate cuts (this week)
                    2. Medium-term strategies (this month)
                    3. Long-term habits (next 3 months)
                    4. Specific amount suggestions
                    5. Motivation and tracking tips
                    """

                    tips = get_ai_advice(prompt)
                    st.markdown(tips)

        with ai_tabs[4]:  # Goal Planning
            st.subheader("AI Goal-based Planner")

            goal = st.text_input("Financial Goal", placeholder="E.g., Buy laptop, Travel abroad, Emergency fund")
            amount = st.number_input("Target Amount (₹)", min_value=1000, value=50000)
            timeline = st.selectbox("Timeline", ["1 month", "3 months", "6 months", "1 year", "2 years", "5 years"])

            if st.button("Create Saving Plan"):
                with st.spinner("Creating saving plan..."):
                    prompt = f"""
                    Goal: {goal}
                    Amount: ₹{amount}
                    Timeline: {timeline}

                    Create a detailed saving plan:
                    1. Monthly/weekly saving target
                    2. Where to keep the money
                    3. Progress tracking method
                    4. Motivation tips
                    5. What to do if you fall behind
                    """

                    plan = get_ai_advice(prompt)
                    st.markdown(plan)

        with ai_tabs[5]:  # Income-Expense
            st.subheader("AI Income-Expense Analyzer")

            col1, col2 = st.columns(2)
            with col1:
                income_sources = st.text_area("Income Sources", placeholder="E.g., Salary: ₹30,000, Freelance: ₹5,000")
            with col2:
                expense_categories = st.text_area("Expense Categories",
                                                  placeholder="E.g., Rent: ₹8,000, Food: ₹6,000, Transport: ₹3,000")

            if st.button("Analyze & Optimize"):
                with st.spinner("Analyzing your finances..."):
                    prompt = f"""
                    Income Sources: {income_sources}
                    Expenses: {expense_categories}

                    Analyze and provide:
                    1. Spending pattern insights
                    2. Optimization opportunities
                    3. Saving potential
                    4. Budget allocation suggestions
                    5. Warning signs to watch for
                    """

                    analysis = get_ai_advice(prompt)
                    st.markdown(analysis)

        with ai_tabs[6]:  # IPO Analysis
            st.subheader("AI IPO Analyzer")

            ipo_name = st.text_input("IPO/Company Name", placeholder="E.g., LIC, Zomato, Paytm")

            if st.button("Analyze IPO"):
                with st.spinner("Generating IPO analysis..."):
                    prompt = f"""
                    Analyze {ipo_name} IPO for retail investors:

                    Provide:
                    1. Company business assessment
                    2. Valuation analysis
                    3. Strengths and risks
                    4. Who should apply
                    5. Who should avoid
                    6. Historical context
                    7. Long-term prospects
                    """

                    analysis = get_ai_advice(prompt)
                    st.markdown(analysis)

        with ai_tabs[7]:  # News Summarizer
            st.subheader("AI Financial News Summarizer")

            news_text = st.text_area(
                "Paste Financial News/Article",
                placeholder="Paste financial news text here...",
                height=200
            )

            if st.button("Summarize News"):
                with st.spinner("Summarizing..."):
                    if news_text:
                        prompt = f"""
                        Summarize this financial news for a beginner:

                        {news_text}

                        Provide:
                        1. Key points (bullet points)
                        2. Impact on investors
                        3. Action items (if any)
                        4. Simple explanation
                        5. Related concepts to learn
                        """

                        summary = get_ai_advice(prompt)
                        st.markdown(summary)

        with ai_tabs[8]:  # Finance Simplifier
            st.subheader("AI Finance Simplifier")

            complex_text = st.text_area(
                "Complex Finance Text",
                placeholder="Paste complex financial text here...",
                height=200
            )

            if st.button("Simplify Text"):
                with st.spinner("Simplifying..."):
                    if complex_text:
                        simplified = simplify_finance_text(complex_text)
                        st.markdown(simplified)

        with ai_tabs[9]:  # Myth Buster
            st.subheader("AI Financial Myth Buster")

            myth = st.text_input(
                "Financial Myth to Bust",
                placeholder="E.g., You need lots of money to start investing"
            )

            if st.button("Bust This Myth"):
                with st.spinner("Busting myth..."):
                    if myth:
                        busted = bust_myth(myth)
                        st.markdown(busted)

        st.divider()
        st.subheader("AI Chat with Real-life Examples")
        for chat in st.session_state.chat_history:
            with st.chat_message(chat["role"]):
                st.write(chat["content"])
        if prompt := st.chat_input("Ask any finance question..."):
            st.session_state.chat_history.append({"role": "user", "content": prompt})
            with st.chat_message("user"):
                st.write(prompt)
            with st.chat_message("assistant"):
                with st.spinner("Thinking..."):
                    if "example" in prompt.lower() or "explain with" in prompt.lower():
                        response = generate_real_life_example(prompt)
                    else:
                        response = get_ai_advice(prompt, "General financial advice")
                    st.write(response)
                    st.session_state.chat_history.append({"role": "assistant", "content": response})

elif selected == "Financial Tools":
    st.markdown("<h1 class='main-header'>Financial Calculators</h1>", unsafe_allow_html=True)
    calc_tabs = st.tabs([
        "EMI Calculator",
        "SIP Calculator",
        "Savings Calculator",
        "Tax Calculator",
        "Retirement Planner",
        "Goal Planner"
    ])

    with calc_tabs[0]:  # EMI Calculator
        st.subheader("EMI Calculator")
        col1, col2 = st.columns(2)
        with col1:
            principal = st.number_input("Loan Amount (₹)", min_value=0, value=1000000, step=10000, key="emi_principal")
            tenure = st.number_input("Loan Tenure (Years)", min_value=1, max_value=30, value=20, key="emi_tenure")
        with col2:
            rate = st.number_input("Interest Rate (% p.a.)", min_value=0.0, value=8.5, step=0.1, key="emi_rate")

        if st.button("Calculate EMI", key="calc_emi"):
            emi = calculate_emi(principal, rate, tenure)
            total_payment = emi * tenure * 12
            interest_paid = total_payment - principal

            st.success(f"**Monthly EMI:** ₹{emi:,.2f}")

            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Total Payment", f"₹{total_payment:,.0f}")
            with col2:
                st.metric("Principal", f"₹{principal:,.0f}")
            with col3:
                st.metric("Interest Paid", f"₹{interest_paid:,.0f}")

            st.subheader("Year-wise Breakdown")
            schedule = []
            remaining = principal
            monthly_rate = rate / 12 / 100

            for year in range(1, tenure + 1):
                year_interest = 0
                year_principal = 0
                for month in range(12):
                    month_interest = remaining * monthly_rate
                    month_principal = emi - month_interest
                    year_interest += month_interest
                    year_principal += month_principal
                    remaining -= month_principal
                schedule.append({
                    'Year': year,
                    'Principal Paid': year_principal,
                    'Interest Paid': year_interest,
                    'Remaining Balance': remaining
                })

            df_schedule = pd.DataFrame(schedule)
            st.dataframe(df_schedule.style.format({
                'Principal Paid': '₹{:,.0f}',
                'Interest Paid': '₹{:,.0f}',
                'Remaining Balance': '₹{:,.0f}'
            }), use_container_width=True)

    with calc_tabs[1]:  # SIP Calculator
        st.subheader("SIP Calculator")
        col1, col2 = st.columns(2)
        with col1:
            monthly = st.number_input("Monthly Investment (₹)", min_value=500, value=5000, step=500, key="sip_monthly")
            years = st.number_input("Investment Period (Years)", min_value=1, max_value=40, value=10, key="sip_years")
        with col2:
            rate = st.number_input("Expected Return (% p.a.)", min_value=0.0, value=12.0, step=0.5, key="sip_rate")

        if st.button("Calculate SIP Returns", key="calc_sip"):
            final_value = calculate_sip(monthly, rate, years)
            invested = monthly * years * 12
            returns = final_value - invested

            st.success(f"**Future Value:** ₹{final_value:,.2f}")

            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Amount Invested", f"₹{invested:,.0f}")
            with col2:
                st.metric("Wealth Gained", f"₹{returns:,.0f}")
            with col3:
                return_pct = (returns / invested) * 100 if invested > 0 else 0
                st.metric("Returns", f"{return_pct:.1f}%")

            st.subheader("Yearly Projection")
            projection = []
            for year in range(1, years + 1):
                year_value = calculate_sip(monthly, rate, year)
                projection.append({
                    'Year': year,
                    'Value': year_value,
                    'Invested': monthly * 12 * year
                })

            df_projection = pd.DataFrame(projection)
            fig, ax = plt.subplots()
            ax.plot(df_projection['Year'], df_projection['Value'], 'g-', linewidth=2, label='Portfolio Value')
            ax.plot(df_projection['Year'], df_projection['Invested'], 'b--', linewidth=2, label='Amount Invested')
            ax.set_xlabel('Year')
            ax.set_ylabel('Amount (₹)')
            ax.set_title('SIP Growth Projection')
            ax.legend()
            ax.grid(True, alpha=0.3)
            st.pyplot(fig)

    with calc_tabs[2]:  # Savings Calculator
        st.subheader("Savings Calculator")
        col1, col2 = st.columns(2)
        with col1:
            initial = st.number_input("Initial Amount (₹)", min_value=0, value=0, step=1000, key="savings_initial")
            monthly_save = st.number_input("Monthly Savings (₹)", min_value=0, value=5000, step=500, key="savings_monthly")
            years = st.number_input("Savings Period (Years)", min_value=1, max_value=50, value=10, key="savings_years")
        with col2:
            rate = st.number_input("Interest Rate (% p.a.)", min_value=0.0, value=6.5, step=0.1, key="savings_rate")
            compounding = st.selectbox("Compounding", ["Monthly", "Quarterly", "Yearly"], key="savings_compounding")

        if st.button("Calculate Savings", key="calc_savings"):
            if compounding == "Monthly":
                periods = years * 12
                period_rate = rate / 12 / 100
            elif compounding == "Quarterly":
                periods = years * 4
                period_rate = rate / 4 / 100
            else:
                periods = years
                period_rate = rate / 100
                monthly_save *= 12

            future_value = initial
            for _ in range(periods):
                future_value += monthly_save
                future_value *= (1 + period_rate)

            total_saved = initial + (monthly_save * periods)
            interest_earned = future_value - total_saved

            st.success(f"**Future Value:** ₹{future_value:,.2f}")

            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Total Saved", f"₹{total_saved:,.0f}")
            with col2:
                st.metric("Interest Earned", f"₹{interest_earned:,.0f}")
            with col3:
                return_pct = (interest_earned / total_saved) * 100 if total_saved > 0 else 0
                st.metric("Effective Return", f"{return_pct:.1f}%")

    with calc_tabs[3]:  # Tax Calculator
        st.subheader("Capital Gains Tax Calculator")
        col1, col2 = st.columns(2)
        with col1:
            buy_price = st.number_input("Buy Price (₹)", min_value=0.0, value=1000.0, key="tax_buy")
            sell_price = st.number_input("Sell Price (₹)", min_value=0.0, value=1500.0, key="tax_sell")
            quantity = st.number_input("Quantity", min_value=1, value=100, key="tax_quantity")
        with col2:
            holding_months = st.number_input("Holding Period (Months)", min_value=0, value=18, key="tax_holding")
            asset_type = st.selectbox("Asset Type", ["Equity", "Debt", "Real Estate", "Others"], key="tax_asset")

        if st.button("Calculate Tax", key="calc_tax"):
            gains = (sell_price - buy_price) * quantity
            tax = calculate_tax(gains, holding_months, asset_type.lower())

            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Capital Gains", f"₹{gains:,.0f}")
            with col2:
                st.metric("Tax Payable", f"₹{tax:,.0f}")
            with col3:
                tax_rate = (tax / gains) * 100 if gains > 0 else 0
                st.metric("Effective Tax Rate", f"{tax_rate:.1f}%")

            st.info(f"""
            **Tax Calculation Details:**
            - **Asset Type:** {asset_type}
            - **Holding Period:** {holding_months} months ({'Short-term' if holding_months < (12 if asset_type == 'Equity' else 36) else 'Long-term'})
            """)

    with calc_tabs[4]:  # Retirement Planner
        st.subheader("Retirement Planner")
        col1, col2 = st.columns(2)
        with col1:
            current_age = st.number_input("Current Age", min_value=18, max_value=70, value=25, key="retire_age_current")
            retirement_age = st.number_input("Retirement Age", min_value=40, max_value=80, value=60, key="retire_age_retire")
            current_savings = st.number_input("Current Savings (₹)", min_value=0, value=100000, step=10000, key="retire_savings")
        with col2:
            monthly_save = st.number_input("Monthly Savings (₹)", min_value=0, value=10000, step=1000, key="retire_monthly")
            expected_return = st.number_input("Expected Return (% p.a.)", min_value=0.0, value=8.0, step=0.5, key="retire_return")
            inflation = st.number_input("Expected Inflation (% p.a.)", min_value=0.0, value=6.0, step=0.1, key="retire_inflation")

        monthly_expense_now = st.number_input("Current Monthly Expense (₹)", min_value=0, value=30000, step=1000, key="retire_expense")

        if st.button("Calculate Retirement Corpus", key="calc_retire"):
            years_to_retire = retirement_age - current_age
            retirement_years = 30

            future_monthly_expense = monthly_expense_now * ((1 + inflation / 100) ** years_to_retire)
            corpus_needed = future_monthly_expense * 12 * retirement_years
            corpus_accumulated = calculate_future_value(current_savings, expected_return, years_to_retire, monthly_save)

            shortfall = max(0, corpus_needed - corpus_accumulated)

            st.success(f"**Retirement Corpus Needed:** ₹{corpus_needed:,.0f}")
            st.success(f"**Corpus Accumulated:** ₹{corpus_accumulated:,.0f}")

            if shortfall > 0:
                st.error(f"**Shortfall:** ₹{shortfall:,.0f}")
                additional_monthly = shortfall / (((1 + expected_return / 12 / 100) ** (years_to_retire * 12) - 1) / (expected_return / 12 / 100))
                st.warning(f"**Additional Monthly Savings Needed:** ₹{additional_monthly:,.0f}")
            else:
                st.success("**You're on track!**")

    with calc_tabs[5]:  # Goal Planner
        st.subheader("Goal-based Financial Planner")
        goal_name = st.text_input("Goal Name", placeholder="e.g., Car, House, Education", key="goal_name")
        goal_amount = st.number_input("Goal Amount (₹)", min_value=0, value=500000, step=10000, key="goal_amount")
        goal_years = st.number_input("Years to Goal", min_value=1, max_value=50, value=5, key="goal_years")
        expected_return = st.number_input("Expected Return (% p.a.)", min_value=0.0, value=8.0, step=0.5, key="goal_return")

        if st.button("Calculate Saving Plan", key="calc_goal"):
            monthly_rate = expected_return / 12 / 100
            months = goal_years * 12

            if monthly_rate > 0:
                monthly_save = goal_amount * monthly_rate / ((1 + monthly_rate) ** months - 1)
            else:
                monthly_save = goal_amount / months

            st.success(f"**Monthly Saving Needed:** ₹{monthly_save:,.2f}")

            progress_data = []
            accumulated = 0
            for year in range(1, goal_years + 1):
                for month in range(1, 13):
                    accumulated += monthly_save
                    accumulated *= (1 + monthly_rate)
                progress_data.append({
                    'Year': year,
                    'Amount': accumulated,
                    'Target %': min(100, (accumulated / goal_amount) * 100)
                })

            df_progress = pd.DataFrame(progress_data)
            fig, ax = plt.subplots()
            ax.plot(df_progress['Year'], df_progress['Amount'], 'b-', linewidth=2, marker='o', label='Accumulated')
            ax.axhline(y=goal_amount, color='r', linestyle='--', label='Target')
            ax.set_xlabel('Year')
            ax.set_ylabel('Amount (₹)')
            ax.set_title(f'Progress towards {goal_name}')
            ax.legend()
            ax.grid(True, alpha=0.3)
            st.pyplot(fig)

# ==================== FOOTER ====================
st.divider()
footer_cols = st.columns(3)
with footer_cols[1]:
    st.caption("FinBot • Educational Tool")
    st.caption("Always consult a financial advisor for personal advice")