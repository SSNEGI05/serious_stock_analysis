# --- 1. IMPORTS ---
import streamlit as st
import pandas as pd
import yfinance as yf
import plotly.graph_objects as go
import time 
from prophet import Prophet
from prophet.plot import plot_plotly 
import logging 
import numpy as np 
import plotly.io as pio # --- FIX: Added missing import ---

# Suppress informational messages
logging.getLogger('prophet').setLevel(logging.WARNING)
logging.getLogger('cmdstanpy').setLevel(logging.WARNING)

# --- 2. PAGE CONFIG ---
st.set_page_config(
    page_title="US Stock Analyzer", 
    layout="wide",
    page_icon="💹" 
)

# --- 3. HELPER FUNCTION ---
def format_large_number(num):
    """Formats large numbers (assumes USD)."""
    prefix = "$" 
    if pd.isna(num): return 'N/A'
    try: num_float = float(num)
    except (ValueError, TypeError): return 'N/A' 
    num_abs = abs(num_float)
    if num_abs >= 1e12: suffix = 'T'; val = num_float / 1e12
    elif num_abs >= 1e9: suffix = 'B'; val = num_float / 1e9
    elif num_abs >= 1e6: suffix = 'M'; val = num_float / 1e6
    elif num_abs >= 1e3: suffix = 'K'; val = num_float / 1e3
    else: suffix = ''; val = num_float
    sign = "-" if num_float < 0 else ""
    formatted_val = f"{abs(val):.2f}" 
    if formatted_val.endswith(".00") and abs(val) >= 1: formatted_val = formatted_val[:-3]
    elif abs(val) < 1 and val != 0: formatted_val = f"{abs(val):.2f}" 
    elif val == 0: formatted_val = "0" 
    return f'{sign}{prefix}{formatted_val}{suffix}'.strip() 

# --- 4. CACHED DATA FUNCTIONS ---
@st.cache_data(ttl=3600) 
def get_company_info(_ticker):
    """Gets company .info dictionary AND current price. Cached."""
    time.sleep(0.5) 
    try:
        stock = yf.Ticker(_ticker)
        info = stock.info
        if not info or info.get('quoteType') == 'UNKNOWN': 
             price = info.get('regularMarketPrice') if info else None
             if not price: 
                hist_daily = stock.history(period="5d", interval="1d")
                if not hist_daily.empty: price = hist_daily['Close'].iloc[-1]
                else: price = info.get('previousClose', 'N/A') if info else 'N/A'
             if info: info['currentPrice'] = price 
             else: info = {'currentPrice': price} 
             if price == 'N/A': return None 
        else:
             current_price = info.get('regularMarketPrice') 
             if current_price is None:
                 hist_daily = stock.history(period="5d", interval="1d") 
                 if not hist_daily.empty: current_price = hist_daily['Close'].iloc[-1]
                 else: current_price = info.get('previousClose', 'N/A') 
             info['currentPrice'] = current_price
        if not isinstance(info.get('currentPrice'), (int, float)):
             fallback_price = info.get('previousClose')
             if isinstance(fallback_price, (int, float)): info['currentPrice'] = fallback_price
             else: info['currentPrice'] = 'N/A' 
        return info
    except Exception as e:
        st.error(f"yfinance error info/price for {_ticker}: {e}.")
        return None

@st.cache_data(ttl=600) 
def get_price_history(_ticker, _period, _interval):
    """Gets price history. Cached based on ticker, period, interval."""
    time.sleep(0.5) 
    try:
        stock = yf.Ticker(_ticker)
        hist = stock.history(period=_period, interval=_interval)
        if hist.empty: return None 
        if isinstance(hist.index, pd.DatetimeIndex) and hist.index.tz is not None:
             hist.index = hist.index.tz_localize(None)
        if 'Date' not in hist.columns and isinstance(hist.index, pd.DatetimeIndex):
             hist = hist.reset_index()
        if 'Date' in hist.columns: 
             hist['Date'] = pd.to_datetime(hist['Date'])
             cols = ['Date'] + [col for col in hist.columns if col != 'Date']
             hist = hist[cols]
        hist['Close'] = pd.to_numeric(hist['Close'], errors='coerce')
        hist = hist.dropna(subset=['Close']) 
        return hist
    except Exception as e: return None

@st.cache_data(ttl=86400) 
def get_fundamentals(_ticker):
    """Gets all 3 financial statements. Checks individually. Cached."""
    time.sleep(1) 
    income, balance, cashflow = None, None, None 
    failed = []
    try:
        stock = yf.Ticker(_ticker)
        with st.empty(): 
            try:
                income = stock.quarterly_financials
                if not isinstance(income, pd.DataFrame) or income.empty: income = None; failed.append("Income")
            except Exception: income = None; failed.append("Income")
            try:
                balance = stock.quarterly_balance_sheet
                if not isinstance(balance, pd.DataFrame) or balance.empty: balance = None; failed.append("Balance")
            except Exception: balance = None; failed.append("Balance")
            try:
                cashflow = stock.quarterly_cashflow
                if not isinstance(cashflow, pd.DataFrame) or cashflow.empty: cashflow = None; failed.append("Cashflow")
            except Exception: cashflow = None; failed.append("Cashflow")
        if income is None and balance is None and cashflow is None: return None, None, None
        return income, balance, cashflow
    except Exception as e: 
        st.error(f"yfinance error fundamentals for {_ticker}: {e}")
        return None, None, None

@st.cache_data(ttl=86400) 
def run_prophet_forecast(_price_data_5y, _ticker, days_to_forecast=365):
    """Runs Prophet forecast with floor=0. Cached."""
    if _price_data_5y is None or _price_data_5y.empty: return None, None
    df_prophet = _price_data_5y.copy()
    if 'Date' not in df_prophet.columns:
        if isinstance(df_prophet.index, pd.DatetimeIndex): df_prophet = df_prophet.reset_index()
        else: return None, None
    df_prophet = df_prophet[['Date', 'Close']]; df_prophet.columns = ['ds', 'y']
    df_prophet['ds'] = pd.to_datetime(df_prophet['ds'])
    df_prophet['floor'] = 0 
    df_prophet.dropna(subset=['y'], inplace=True)
    if df_prophet.empty or len(df_prophet) < 20: return None, None
    try:
        model = Prophet(daily_seasonality=False, weekly_seasonality=True, yearly_seasonality=True, interval_width=0.95, seasonality_mode='additive', changepoint_prior_scale=0.1) 
        with st.empty(): model.fit(df_prophet) 
        future = model.make_future_dataframe(periods=days_to_forecast); future['floor'] = 0 
        forecast = model.predict(future)
        forecast[['yhat', 'yhat_lower', 'yhat_upper']] = forecast[['yhat', 'yhat_lower', 'yhat_upper']].clip(lower=0)
        return model, forecast
    except Exception as e:
        st.error(f"Error during Prophet modeling for {_ticker}: {e}.")
        return None, None

# --- 5. DATA PROCESSING FUNCTIONS ---
def find_metric_row(possible_names, df_index):
    if df_index is None or not isinstance(df_index, pd.Index): return None; 
    df_index_lower_map = {str(idx).lower().strip(): idx for idx in df_index} 
    for name in possible_names:
        if name.lower().strip() in df_index_lower_map: return df_index_lower_map[name.lower().strip()] 
    return None 

@st.cache_data(ttl=86400) 
def build_key_metrics(income_stmt):
    """Processes the raw income statement."""
    if income_stmt is None or income_stmt.empty: return pd.DataFrame()
    row_options = {'Total Revenue': ['Total Revenue', 'Revenue'],'Gross Profit': ['Gross Profit'],'Cost of Revenue': ['Cost Of Revenue', 'Cost Of Goods Sold'],'Total Operating Expenses': ['Total Operating Expenses', 'Operating Expense'],'Operating Income': ['Operating Income', 'EBIT'],'Interest Expense': ['Interest Expense', 'Interest Expense Non Operating'],'Pretax Income': ['Pretax Income', 'Income Before Tax'],'Tax Provision': ['Tax Provision', 'Income Tax Expense'],'Net Income': ['Net Income', 'Net Income From Continuing Operations', 'Net Income Common Stockholders', 'Net Income Applicable To Common Shareholders']}
    found_rows = {p_name: find_metric_row(opts, income_stmt.index) for p_name, opts in row_options.items() if find_metric_row(opts, income_stmt.index)}
    
    # --- FIX: Moved Gross Profit calculation logic ---
    gp_raw_name = found_rows.get('Gross Profit')
    rev_raw_name = found_rows.get('Total Revenue')
    cogs_raw_name = found_rows.get('Cost of Revenue')
    
    # Try calculating Gross Profit if missing AND required components exist
    if not gp_raw_name and rev_raw_name and cogs_raw_name:
         try: 
             rev = pd.to_numeric(income_stmt.loc[rev_raw_name], errors='coerce')
             cogs = pd.to_numeric(income_stmt.loc[cogs_raw_name], errors='coerce')
             # Calculate GP series
             calculated_gp = rev - cogs
             # Add calculated GP to the original DataFrame (or a copy)
             # Important: Use a name that won't clash if 'Gross Profit' *does* exist sometimes
             income_stmt = income_stmt.copy() # Work on a copy to be safe
             income_stmt.loc['Calculated Gross Profit'] = calculated_gp
             found_rows['Gross Profit'] = 'Calculated Gross Profit' # Update found_rows map
             gp_raw_name = 'Calculated Gross Profit' # Use the calculated name
         except Exception as e: 
              st.warning(f"Could not calculate Gross Profit: {e}")
              pass # Calculation failed, proceed without it

    if 'Total Revenue' not in found_rows or 'Net Income' not in found_rows: return pd.DataFrame() 
    
    # Use only the raw names we *definitely* have for metrics_df
    raw_rows_to_use = [name for name in found_rows.values() if name is not None] # Ensure no None values
    if not raw_rows_to_use: return pd.DataFrame() # Should not happen if Rev/NI check passed
        
    try: 
        metrics_df = income_stmt.loc[raw_rows_to_use]
    except KeyError: 
        # This might happen if 'Calculated Gross Profit' wasn't successfully added/handled
        st.warning("KeyError accessing rows for Key Metrics.")
        return pd.DataFrame() 
        
    revenue_growth = np.nan; ni_raw = found_rows['Net Income']; rev_raw = found_rows['Total Revenue']
    if rev_raw in metrics_df.index and metrics_df.loc[rev_raw].notna().any(): 
        try: revenue_growth = metrics_df.loc[rev_raw].iloc[::-1].pct_change() * 100; revenue_growth = revenue_growth.iloc[::-1]
        except Exception: revenue_growth = np.nan
    net_income_growth = np.nan
    if ni_raw in metrics_df.index and metrics_df.loc[ni_raw].notna().any(): 
        try: net_income_growth = metrics_df.loc[ni_raw].iloc[::-1].pct_change() * 100; net_income_growth = net_income_growth.iloc[::-1]
        except Exception: net_income_growth = np.nan
        
    final_index_order = ['Total Revenue', 'Revenue Growth %', 'Gross Profit', 'Total Operating Expenses', 'Operating Income', 'Interest Expense', 'Pretax Income', 'Tax Provision', 'Net Income', 'Net Income Growth %']
    formatted_df = pd.DataFrame(index=final_index_order)
    
    def get_val(p_name, c_date): 
        raw = found_rows.get(p_name)
        # Check if raw name exists AND column exists AND raw name is in metrics_df index
        if raw and c_date in metrics_df.columns and raw in metrics_df.index: 
            return metrics_df.at[raw, c_date]
        return np.nan 
        
    for col_date in metrics_df.columns:
        clean_date = col_date.strftime('%d %b %Y') 
        new_col = {
            'Total Revenue': format_large_number(get_val('Total Revenue', col_date)), 
            'Revenue Growth %': f"{revenue_growth.get(col_date, 'N/A'):.1f}%" if isinstance(revenue_growth, pd.Series) and pd.notna(revenue_growth.get(col_date)) else 'N/A', 
            'Gross Profit': format_large_number(get_val('Gross Profit', col_date)), 
            'Total Operating Expenses': format_large_number(get_val('Total Operating Expenses', col_date)), 
            'Operating Income': format_large_number(get_val('Operating Income', col_date)), 
            'Interest Expense': format_large_number(get_val('Interest Expense', col_date)), 
            'Pretax Income': format_large_number(get_val('Pretax Income', col_date)), 
            'Tax Provision': format_large_number(get_val('Tax Provision', col_date)), 
            'Net Income': format_large_number(get_val('Net Income', col_date)), 
            'Net Income Growth %': f"{net_income_growth.get(col_date, 'N/A'):.1f}%" if isinstance(net_income_growth, pd.Series) and pd.notna(net_income_growth.get(col_date)) else 'N/A'
        }
        formatted_df[clean_date] = pd.Series(new_col)
        
    formatted_df = formatted_df.rename(index={'Operating Income': 'Operating Income (EBIT)'})
    return formatted_df.dropna(how='all')


@st.cache_data(ttl=86400)
def build_balance_sheet(balance_sheet_raw):
    """Processes the raw balance sheet (robust US names)."""
    if balance_sheet_raw is None or balance_sheet_raw.empty: return pd.DataFrame()
    row_options = {'Current Assets': ['Current Assets', 'Total Current Assets'],'Fixed Assets (Non-Current)': ['Total Non Current Assets', 'Net PPE', 'Property Plant Equipment Net'],'Current Liabilities': ['Current Liabilities', 'Total Current Liabilities'],'Non-Current Liabilities': ['Total Non Current Liabilities Net Minority Interest', 'Total Non Current Liabilities', 'Long Term Debt And Other Liabilities'],'Total Equity': ['Stockholders Equity', 'Total Equity Gross Minority Interest', 'Total Stockholder Equity', 'Common Stock Equity'],'Total Assets': ['Total Assets'],'Total Liabilities': ['Total Liabilities Net Minority Interest', 'Total Liabilities']}
    found_rows = {} 
    final_order = ['Current Assets', 'Fixed Assets (Non-Current)', 'Current Liabilities', 'Non-Current Liabilities', 'Total Equity']
    # Check if primary rows exist using the helper
    current_assets_found = find_metric_row(row_options['Current Assets'], balance_sheet_raw.index)
    fixed_assets_found = find_metric_row(row_options['Fixed Assets (Non-Current)'], balance_sheet_raw.index)
    
    if not current_assets_found or not fixed_assets_found: 
        final_order = ['Total Assets', 'Total Liabilities', 'Total Equity'] 
        st.info("Using Total Assets/Liabilities for Balance Sheet.")

    for pretty_name in final_order: 
        raw_name_found = find_metric_row(row_options.get(pretty_name, []), balance_sheet_raw.index)
        if raw_name_found: found_rows[pretty_name] = raw_name_found
        
    if not found_rows or not any(k in found_rows for k in final_order): return pd.DataFrame() 
    
    raw_rows_to_use = [name for name in found_rows.values() if name] # Filter out potential Nones
    if not raw_rows_to_use: return pd.DataFrame()

    try: 
        metrics_df = balance_sheet_raw.loc[raw_rows_to_use]
    except KeyError: return pd.DataFrame() 
        
    actual_final_order = [p for p in final_order if p in found_rows]
    formatted_df = pd.DataFrame(index=actual_final_order)
    
    for col_date in metrics_df.columns:
        clean_date = col_date.strftime('%d %b %Y'); 
        new_col = {}
        for pretty_name, raw_name in found_rows.items():
             if pretty_name in actual_final_order and raw_name in metrics_df.index: 
                 new_col[pretty_name] = format_large_number(metrics_df.at[raw_name, col_date])
        formatted_df[clean_date] = pd.Series(new_col) 
        
    return formatted_df.dropna(how='all').reindex(actual_final_order).dropna(how='all') 

@st.cache_data(ttl=86400)
def build_cash_flow(cash_flow_raw):
    """Processes the raw cash flow statement (robust US names)."""
    if cash_flow_raw is None or cash_flow_raw.empty: return pd.DataFrame()
    row_options = {'Cash Flow from Operations': ['Operating Cash Flow', 'Cash Flow From Continuing Operating Activities', 'Net Cash Provided By Operating Activities'],'Cash Flow from Investing': ['Investing Cash Flow', 'Cash Flow From Continuing Investing Activities', 'Net Cash Used For Investing Activities'],'Cash Flow from Financing': ['Financing Cash Flow', 'Cash Flow From Continuing Financing Activities', 'Net Cash Used Provided By Financing Activities'],'Net Change in Cash': ['Net Change In Cash', 'Change In Cash', 'Cash Change During Period', 'Net Increase Decrease In Cash']}
    found_rows = {} 
    final_order = ['Cash Flow from Operations', 'Cash Flow from Investing', 'Cash Flow from Financing', 'Net Change in Cash']
    for pretty_name in final_order: 
        raw_name_found = find_metric_row(row_options.get(pretty_name, []), cash_flow_raw.index)
        if raw_name_found: found_rows[pretty_name] = raw_name_found
        
    if not found_rows: return pd.DataFrame() 
    
    raw_rows_to_use = [name for name in found_rows.values() if name] # Filter Nones
    if not raw_rows_to_use: return pd.DataFrame()

    try: 
        metrics_df = cash_flow_raw.loc[raw_rows_to_use]
    except KeyError: return pd.DataFrame()
        
    actual_final_order = [p for p in final_order if p in found_rows]
    formatted_df = pd.DataFrame(index=actual_final_order)
    
    for col_date in metrics_df.columns:
        clean_date = col_date.strftime('%d %b %Y'); 
        new_col = {}
        for pretty_name, raw_name in found_rows.items():
             if raw_name in metrics_df.index: 
                 new_col[pretty_name] = format_large_number(metrics_df.at[raw_name, col_date])
        formatted_df[clean_date] = pd.Series(new_col) 
        
    return formatted_df.dropna(how='all').reindex(actual_final_order).dropna(how='all') 

# --- 6. TITLE ---
st.title("💹 US Stock Analysis Platform") 

# --- 7. SESSION STATE & CACHE CLEARING ---
if "analysis_run" not in st.session_state: st.session_state.analysis_run = False
if "current_ticker" not in st.session_state: st.session_state.current_ticker = ""
def reset_analysis_and_clear_cache():
    st.cache_data.clear() 
    st.session_state.analysis_run = False
    st.session_state.current_ticker = st.session_state.get("ticker_input", "") 

# --- 8. THE INPUT SECTION ---
st.header("🔍 1. Enter US Stock Ticker") 
ticker_input_value = st.text_input("Enter US Ticker (e.g., AAPL, MSFT, GOOGL):", st.session_state.get("current_ticker", "AAPL"), key="ticker_input") 
# Removed on_change from text_input

if st.button("🚀 Run Analysis", key="run_button"): 
    if ticker_input_value: 
        new_ticker_upper = ticker_input_value.upper()
        # Clear cache ONLY if ticker changed
        if new_ticker_upper != st.session_state.current_ticker:
             reset_analysis_and_clear_cache() 
             st.session_state.current_ticker = new_ticker_upper 
        st.session_state.analysis_run = True 
        st.rerun() 
    else: 
        st.warning("Please enter a ticker symbol.")
        reset_analysis_and_clear_cache() 
        st.rerun() 

# --- 9. THE MAIN APP LOGIC ---
ticker_symbol_to_analyze = st.session_state.get("current_ticker", "")
if st.session_state.analysis_run and ticker_symbol_to_analyze:
    
    with st.spinner(f"Pulling all data for {ticker_symbol_to_analyze}..."):
        info_data = get_company_info(ticker_symbol_to_analyze) 
        if not info_data: st.error(f"Halting: Failed info fetch."); st.session_state.analysis_run = False; st.stop()
        quote_type = info_data.get('quoteType', 'UNKNOWN'); is_stock_like = quote_type in ['EQUITY', 'DR', 'ADR']
        income_stmt_raw, balance_sheet_raw, cash_flow_raw = None, None, None 
        if is_stock_like: income_stmt_raw, balance_sheet_raw, cash_flow_raw = get_fundamentals(ticker_symbol_to_analyze)
        price_data_5y = get_price_history(ticker_symbol_to_analyze, "5y", "1d") 
        if price_data_5y is None or price_data_5y.empty: st.error(f"Halting: Failed 5Y history fetch."); st.session_state.analysis_run = False; st.stop() 
        
    currency = "USD"; current_price = info_data.get('currentPrice', 'N/A')
    formatted_current_price = format_large_number(current_price) if isinstance(current_price, (int, float)) else 'N/A'
    
    st.subheader(f"Key Data Snapshot for {ticker_symbol_to_analyze}") 
    mkt_cap = info_data.get('marketCap'); pe_ratio = info_data.get('trailingPE'); fwd_pe_ratio = info_data.get('forwardPE')
    col1, col2, col3, col4 = st.columns(4)
    with col1: st.metric("Current Price", formatted_current_price)
    with col2: st.metric("Market Cap", format_large_number(mkt_cap) if mkt_cap else "N/A")
    with col3: st.metric("P/E Ratio (TTM)", f"{pe_ratio:.1f}" if pe_ratio else "N/A")
    with col4: st.metric("Forward P/E", f"{fwd_pe_ratio:.1f}" if fwd_pe_ratio else "N/A")
    st.divider() 

    # --- STEP 2: COMPANY PROFILE ---
    st.header("ℹ️ 2. Company Profile"); st.divider() 
    with st.expander("View Company Details", expanded=False): 
        col1, col2 = st.columns([1, 2])
        with col1: st.subheader("Quick Info"); st.write(f"**Company:** {info_data.get('longName', 'N/A')}"); st.write(f"**Sector:** {info_data.get('sector', 'N/A')}"); st.write(f"**Industry:** {info_data.get('industry', 'N/A')}"); st.write(f"**Country:** {info_data.get('country', 'N/A')}"); website = info_data.get('website'); 
        if website: st.link_button("Website 🔗", website) 
        else: st.write("**Website:** N/A")
        with col2: st.subheader("Business Summary"); st.write(info_data.get('longBusinessSummary', 'No summary available.'))

    # --- STEP 3: PRICE CHART ---
    st.header("📈 3. Price Chart"); st.divider() 
    period_options = ["1M", "6M", "YTD", "1Y", "5Y"]
    selected_period = st.radio("Select Time Period:", period_options, index=3, horizontal=True, key="chart_period") 
    period_map = {"1M": ("1mo", "60m"), "6M": ("6mo", "1d"), "YTD": ("ytd", "1d"), "1Y": ("1y", "1d"), "5Y": ("5y", "1d")} 
    yf_period, yf_interval = period_map[selected_period]
    chart_price_data = None 
    with st.spinner(f"Loading {selected_period} chart..."): 
        chart_price_data = get_price_history(ticker_symbol_to_analyze, yf_period, yf_interval) 
    if chart_price_data is not None and not chart_price_data.empty:
        x_axis = chart_price_data.get('Date'); 
        if x_axis is None and isinstance(chart_price_data.index, pd.DatetimeIndex): x_axis = chart_price_data.index
        if x_axis is not None:
            fig = go.Figure(data=[go.Scatter(x=x_axis, y=chart_price_data['Close'], mode='lines', name='Close Price', line=dict(color='royalblue'))]) 
            pio.templates.default = "streamlit" 
            fig.update_layout(title=f"{ticker_symbol_to_analyze} Close Price ({selected_period})", yaxis_title=f"Price ({currency})", xaxis_rangeslider_visible=False, height=400) 
            st.plotly_chart(fig, use_container_width=True)
        else: st.warning(f"Could not determine date axis for {selected_period} chart.")
    else: st.warning(f"Could not load {selected_period} price chart data.")
        
    # --- STEP 4: FUNDAMENTAL DATA ---
    st.header("📊 4. Fundamental Data"); st.divider() 
    if not is_stock_like: st.info("Fundamental data unavailable for non-equity tickers.")
    elif income_stmt_raw is None and balance_sheet_raw is None and cash_flow_raw is None: 
        st.warning(f"Could not load any fundamental statements for {ticker_symbol_to_analyze}.") 
    else:
        key_metrics_df = build_key_metrics(income_stmt_raw) if income_stmt_raw is not None else pd.DataFrame()
        balance_sheet_df = build_balance_sheet(balance_sheet_raw) if balance_sheet_raw is not None else pd.DataFrame()
        cash_flow_df = build_cash_flow(cash_flow_raw) if cash_flow_raw is not None else pd.DataFrame()
        tab1, tab2, tab3 = st.tabs(["Key Metrics", "Balance Sheet Summary", "Cash Flow Summary"])
        with tab1:
            st.subheader("Key Metrics (Quarterly)")
            if not key_metrics_df.empty: st.dataframe(key_metrics_df, use_container_width=True, height=385) 
            elif income_stmt_raw is None: st.info("Income statement data unavailable.")
            else: st.warning("Could not process Key Metrics.") 
        with tab2:
            st.subheader("Balance Sheet Summary (Quarterly)")
            if not balance_sheet_df.empty: st.dataframe(balance_sheet_df, use_container_width=True, height=210) 
            elif balance_sheet_raw is None: st.info("Balance sheet data unavailable.")
            else: st.warning("Could not process Balance Sheet Summary.")
        with tab3:
            st.subheader("Cash Flow Summary (Quarterly)")
            if not cash_flow_df.empty: st.dataframe(cash_flow_df, use_container_width=True, height=175) 
            elif cash_flow_raw is None: st.info("Cash flow data unavailable.")
            else: st.warning("Could not process Cash Flow Summary.")

    # --- STEP 5: TIME-SERIES FORECAST ---
    st.header("🔮 5. Quantitative Forecast (Prophet)"); st.divider() 
    if price_data_5y is not None and not price_data_5y.empty:
        model, forecast = None, None 
        with st.spinner(f"Running time-series analysis for {ticker_symbol_to_analyze}..."):
            model, forecast = run_prophet_forecast(price_data_5y, ticker_symbol_to_analyze, days_to_forecast=365) 
        if model and forecast is not None:
            st.subheader("1-Year Price Forecast Chart")
            st.caption("Disclaimer: Statistical forecast only (95% CI). Not investment advice.") 
            try: 
                 fig_prophet = plot_plotly(model, forecast)
                 if isinstance(current_price, (int, float)):
                      fig_prophet.add_hline(y=current_price, line_dash="dash", line_color="red", annotation_text="Current Price", annotation_position="bottom right", annotation_font_color="red") 
                 fig_prophet.update_layout(title=f"{ticker_symbol_to_analyze} Price Forecast (Next 1 Year)", xaxis_title="Date", yaxis_title="Forecasted Price", height=450) 
                 st.plotly_chart(fig_prophet, use_container_width=True)
            except Exception as e: st.error(f"Error plotting Prophet forecast: {e}")
            st.subheader(f"Forecasted Price Range (Current Price: {formatted_current_price})") 
            st.caption("Table shows model's predicted price range (95% confidence).") 
            today = pd.Timestamp.today().normalize()
            dates_of_interest = {"1 Week": today + pd.DateOffset(weeks=1), "1 Month": today + pd.DateOffset(months=1), "3 Months": today + pd.DateOffset(months=3), "1 Year": today + pd.DateOffset(years=1)}
            summary_data = []
            forecast['ds'] = pd.to_datetime(forecast['ds']) 
            forecast_indexed = forecast.set_index('ds').sort_index() 
            for label, future_date in dates_of_interest.items():
                try:
                     forecast_row = forecast_indexed.asof(future_date) 
                     if pd.isna(forecast_row.name): 
                          closest_date_index = forecast_indexed.index.get_indexer([future_date], method='nearest')[0]
                          closest_date = forecast_indexed.index[closest_date_index]; forecast_row = forecast_indexed.iloc[closest_date_index]
                     else: closest_date = forecast_row.name 
                except Exception: continue 
                yhat = forecast_row.get('yhat'); yhat_lower = forecast_row.get('yhat_lower'); yhat_upper = forecast_row.get('yhat_upper')
                summary_data.append({"Horizon": label, "Date": closest_date.strftime('%d %b %Y'), "Current Price": formatted_current_price, "Forecast Price": format_large_number(yhat) if pd.notna(yhat) else 'N/A', "Lower Bound (95%)": format_large_number(yhat_lower) if pd.notna(yhat_lower) else 'N/A', "Upper Bound (95%)": format_large_number(yhat_upper) if pd.notna(yhat_upper) else 'N/A'})
            if summary_data:
                summary_df = pd.DataFrame(summary_data)
                st.dataframe(summary_df.set_index('Horizon')[['Date', 'Current Price', 'Forecast Price', 'Lower Bound (95%)', 'Upper Bound (95%)']], use_container_width=True)
            else: st.warning("Could not extract forecast summary dates.")
        elif st.session_state.analysis_run: 
             st.warning("Could not generate Prophet forecast.")
    # No message if 5y data failed

    # --- STEP 6: ANALYST RATINGS (REMOVED) ---

# --- Fallback message ---
elif not st.session_state.analysis_run and ticker_input_value: 
     st.info(f"Click 'Run Analysis' to load data for {ticker_input_value.upper()}.")
elif not ticker_input_value:
     st.info("👋 Welcome! Please enter a US ticker symbol and click 'Run Analysis' to begin.") 

