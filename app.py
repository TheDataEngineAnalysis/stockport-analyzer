
import streamlit as st, pandas as pd, plotly.express as px
from portfolio_core import clean, dedupe, fifo_lots, enrich, portfolio_summary

st.set_page_config(page_title="Portfolio Analyzer", layout="wide")
st.title("Portfolio Analyzer")
st.caption("Educational analytics only - not investment advice.")

f = st.sidebar.file_uploader("Upload tradebook CSV", type=["csv"])
st.sidebar.markdown("Columns: symbol, isin, trade_date, exchange, segment, series, trade_type, auction, quantity, price, trade_id, order_id, order_execution_time")
if f is None:
    st.info("Upload a tradebook CSV to begin."); st.stop()

try:
    good, bad = clean(pd.read_csv(f))
except Exception as e:
    st.error(str(e)); st.stop()
if len(bad):
    st.warning(f"{len(bad)} invalid row(s) skipped"); st.dataframe(bad)

trades = dedupe(good)
equity = trades[trades["segment"].isna() | trades["segment"].astype(str).str.upper().isin(["EQ","CM"])]
if len(equity) < len(trades): st.caption(f"{len(trades)-len(equity)} non-equity trades ignored")
trades = equity

open_lots, realized = fifo_lots(trades)
if open_lots.empty:
    st.success("No open positions - everything is sold."); st.dataframe(realized); st.stop()

symbols = sorted(open_lots.symbol.unique())
@st.cache_data(ttl=900)
def fetch(syms):
    try:
        import yfinance as yf
        out = {}
        for s in syms:
            h = yf.Ticker(s + ".NS").history(period="5d")
            if len(h): out[s] = float(h["Close"].iloc[-1])
        return out
    except Exception:
        return {}

auto = fetch(tuple(symbols)) if st.sidebar.checkbox("Fetch live prices (Yahoo, delayed)", True) else {}
st.subheader("Current prices")
edit = st.data_editor(pd.DataFrame({"symbol": symbols, "current_price": [auto.get(s) for s in symbols]}),
                      disabled=["symbol"], hide_index=True)
prices = dict(zip(edit.symbol, edit.current_price))
if edit.current_price.isna().any():
    st.info("Enter a current price for every symbol above to continue."); st.stop()

df = enrich(open_lots, prices)
s = portfolio_summary(trades, df, realized)
c = st.columns(6)
c[0].metric("Invested (open)", f"Rs {s['invested']:,.0f}")
c[1].metric("Value", f"Rs {s['value']:,.0f}")
c[2].metric("Absolute return", f"{s['abs_return_pct']:.2f}%", f"Rs {s['unrealized_pnl']:,.0f}")
c[3].metric("CAGR", f"{s['cagr_pct']:.2f}%")
c[4].metric("XIRR", "n/a" if s["xirr_pct"] is None else f"{s['xirr_pct']:.2f}%")
c[5].metric("Realized P&L", f"Rs {s['realized_pnl']:,.0f}")

a, b = st.columns(2)
a.plotly_chart(px.pie(df.groupby("sector", as_index=False).value.sum(), names="sector", values="value", title="Allocation by sector", hole=.4), use_container_width=True)
b.plotly_chart(px.pie(df.groupby("symbol", as_index=False).value.sum(), names="symbol", values="value", title="Allocation by stock", hole=.4), use_container_width=True)
by = df.groupby(["symbol","sector"], as_index=False).agg(invested=("invested","sum"), value=("value","sum"))
by["abs_return_pct"] = (by.value/by.invested-1)*100
st.plotly_chart(px.bar(by.sort_values("abs_return_pct"), x="symbol", y="abs_return_pct", color="sector", title="Absolute return % by stock"), use_container_width=True)

top = by.value.max()/by.value.sum()*100
if top > 25: st.warning(f"Concentration: largest holding is {top:.1f}% of portfolio")
st.subheader("Open lots"); st.dataframe(df.round(2), use_container_width=True)
if len(realized):
    st.subheader("Realized trades (FIFO)"); st.dataframe(realized.round(2), use_container_width=True)
st.download_button("Download open lots CSV", df.to_csv(index=False), "open_lots.csv")
