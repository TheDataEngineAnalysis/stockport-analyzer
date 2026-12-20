
import streamlit as st, pandas as pd, plotly.express as px
from portfolio_core import clean, enrich, portfolio_summary

st.set_page_config(page_title="Portfolio Analyzer", layout="wide")
st.title("Portfolio Analyzer")
st.caption("Educational analytics only - not investment advice.")

f = st.sidebar.file_uploader("Upload holdings CSV", type=["csv"])
st.sidebar.markdown("Columns: symbol, buy date, buy price, quantity, current price")
if f is None:
    st.info("Upload a CSV to begin."); st.stop()

try:
    good, bad = clean(pd.read_csv(f))
except Exception as e:
    st.error(str(e)); st.stop()
if len(bad): 
    st.warning(f"{len(bad)} invalid row(s) skipped"); st.dataframe(bad)

df = enrich(good)
s = portfolio_summary(df)
c = st.columns(5)
c[0].metric("Invested", f"Rs {s['invested']:,.0f}")
c[1].metric("Value", f"Rs {s['value']:,.0f}")
c[2].metric("Absolute return", f"{s['abs_return_pct']:.2f}%", f"Rs {s['pnl']:,.0f}")
c[3].metric("CAGR", f"{s['cagr_pct']:.2f}%")
c[4].metric("XIRR", "n/a" if s["xirr_pct"] is None else f"{s['xirr_pct']:.2f}%")

a, b = st.columns(2)
a.plotly_chart(px.pie(df.groupby("sector", as_index=False).value.sum(), names="sector", values="value", title="Allocation by sector", hole=.4), use_container_width=True)
b.plotly_chart(px.pie(df, names="symbol", values="value", title="Allocation by stock", hole=.4), use_container_width=True)
st.plotly_chart(px.bar(df.sort_values("abs_return_pct"), x="symbol", y="abs_return_pct", color="sector", title="Absolute return % by holding"), use_container_width=True)

top = df.value.max()/df.value.sum()*100
if top > 25: st.warning(f"Concentration: largest holding is {top:.1f}% of portfolio")
st.dataframe(df.round(2), use_container_width=True)
st.download_button("Download analysis CSV", df.to_csv(index=False), "analysis.csv")
