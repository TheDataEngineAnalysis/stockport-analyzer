
import streamlit as st, pandas as pd
import plotly.graph_objects as go
from portfolio_core import clean, dedupe, fifo_lots, enrich, portfolio_summary
import analysis as an

st.set_page_config(page_title="Portfolio Analyzer - NSE", layout="wide")
st.title("NSE Portfolio Analyzer")
st.caption("Educational analytics based on historical data (hindsight). Not SEBI-registered investment advice.")

f = st.sidebar.file_uploader("Upload tradebook CSV", type=["csv"])
horizon = st.sidebar.selectbox("Your investment horizon", list(an.STOPS), index=1)
stop = an.STOPS[horizon]
if f is None:
    st.info("Upload a tradebook CSV (symbol, trade_date, trade_type, quantity, price ...)."); st.stop()

try: good, bad = clean(pd.read_csv(f))
except Exception as e: st.error(str(e)); st.stop()
if len(bad): st.warning(f"{len(bad)} invalid row(s) skipped"); st.dataframe(bad)
trades = dedupe(good)
trades = trades[trades["segment"].isna() | trades["segment"].astype(str).str.upper().isin(["EQ","CM"])]
open_lots, realized = fifo_lots(trades)

@st.cache_data(ttl=3600, show_spinner="Downloading NSE price history (adjusted for splits/dividends)...")
def load_prices(symbols, start):
    import yfinance as yf
    t = [an.tk(s) for s in symbols]
    d = yf.download(t, start=start, auto_adjust=True, progress=False)["Close"]
    if isinstance(d, pd.Series): d = d.to_frame(t[0])
    d.columns = [c.replace(".NS", "") for c in d.columns]
    return d.dropna(how="all")

@st.cache_data(ttl=86400, show_spinner="Reading fundamentals...")
def load_funda(symbols):
    import yfinance as yf
    out = {}
    for s in symbols:
        try: out[s] = an.fundamentals_row(yf.Ticker(an.tk(s)).info)
        except Exception: out[s] = {}
    return out

mine = sorted(set(trades.symbol))
start = (trades.trade_date.min() - pd.Timedelta(days=400)).strftime("%Y-%m-%d")
allsyms = tuple(sorted(set(mine) | set(an.UNIVERSE) | {an.BENCH}))
try: px = load_prices(allsyms, start)
except Exception as e: st.error(f"Could not download prices: {e}"); st.stop()
px = px.dropna(axis=1, how="all")
if an.BENCH not in px.columns or px.empty:
    st.error("Could not download Nifty 50 / price data from Yahoo Finance (it may be rate-limiting). Click 'Rerun' in a minute."); st.cache_data.clear(); st.stop()
missing = [s for s in mine if s not in px.columns]
if missing: st.warning(f"No NSE price data for: {missing} (check symbols)")
bench = px[an.BENCH]
last_px = {s: float(px[s].dropna().iloc[-1]) for s in mine if s in px.columns and px[s].notna().any()}

open_lots = open_lots[open_lots.symbol.isin(last_px)] if len(open_lots) else open_lots
df = enrich(open_lots, last_px) if len(open_lots) else pd.DataFrame()
reviews = []
for r in (df.itertuples() if len(df) else []):
    if r.symbol in px.columns:
        x = an.lot_review(px, bench, r.symbol, r.buy_date, r.invested, stop)
        if x:
            x["sector"] = r.sector; x["quantity"] = r.quantity; x["alts"] = an.alternatives(px, r.buy_date, r.invested, r.symbol)
            reviews.append(x)
rv = pd.DataFrame(reviews)

t1, t2, t3, t4, t5 = st.tabs(["1 Overview", "2 Verdict per stock", "3 When to exit / add", "4 Better alternatives", "5 Long-term picks today"])

with t1:
    if rv.empty: st.info("No open positions to analyze.")
    else:
        s = portfolio_summary(trades, df, realized)
        c = st.columns(5)
        c[0].metric("Invested (open)", f"Rs {s['invested']:,.0f}")
        c[1].metric("Value now", f"Rs {s['value']:,.0f}")
        c[2].metric("Return", f"{s['abs_return_pct']:.1f}%", f"Rs {s['unrealized_pnl']:,.0f}")
        c[3].metric("XIRR", "n/a" if s["xirr_pct"] is None else f"{s['xirr_pct']:.1f}%")
        c[4].metric("Realized P&L", f"Rs {s['realized_pnl']:,.0f}")
        a, b = st.columns(2)
        a.plotly_chart(__import__("plotly.express").express.pie(rv.groupby("sector", as_index=False).value_now.sum(), names="sector", values="value_now", hole=.4, title="By sector"), use_container_width=True)
        b.plotly_chart(__import__("plotly.express").express.pie(rv.groupby("verdict", as_index=False).value_now.sum(), names="verdict", values="value_now", hole=.4, title="By verdict",
                       color="verdict", color_discrete_map={"Good hold":"#2ca02c","Lagged the market":"#ffbf00","Weak / watch":"#ff7f0e","Wrong stock - replace":"#d62728"}), use_container_width=True)
        top = rv.groupby("symbol").value_now.sum(); 
        if top.max()/top.sum() > .25: st.warning(f"Concentration: {top.idxmax()} is {top.max()/top.sum()*100:.0f}% of portfolio")

with t2:
    if not rv.empty:
        v = rv[["symbol","sector","buy_date","invested","value_now","pnl","return_pct","nifty_return_pct","alpha_pct","verdict"]].copy()
        st.dataframe(v.round(1), use_container_width=True)
        fig = go.Figure([go.Bar(name="Your stock", x=rv.symbol + " " + rv.buy_date.dt.strftime("%b-%y"), y=rv.return_pct),
                         go.Bar(name="Nifty 50 (same dates)", x=rv.symbol + " " + rv.buy_date.dt.strftime("%b-%y"), y=rv.nifty_return_pct)])
        fig.update_layout(barmode="group", title="Return since purchase: stock vs Nifty 50 (%)")
        st.plotly_chart(fig, use_container_width=True)
        if len(realized):
            rr = [an.realized_review(px, r.symbol, r.buy_date, r.sell_date, r.quantity, r.buy_price, r.sell_price) for r in realized.itertuples() if r.symbol in px.columns]
            st.subheader("Past sells: was the exit good?"); st.dataframe(pd.DataFrame([x for x in rr if x]).round(1), use_container_width=True)

with t3:
    if not rv.empty:
        st.write(f"Rules tested for a **{horizon}** horizon: {int(stop*100)}% trailing stop from peak, 200-day moving-average break, and the hindsight peak/low.")
        for r in rv.itertuples():
            with st.expander(f"{r.symbol} (bought {r.buy_date:%d %b %Y}) - {r.verdict}", expanded=False):
                s = px[r.symbol].dropna(); s = s[s.index >= r.buy_date]
                fig = go.Figure(go.Scatter(x=s.index, y=s, name="Adj. close"))
                def mark(d, name, color, sym):
                    if d is not None and pd.notna(d): fig.add_trace(go.Scatter(x=[d], y=[s.loc[d]], mode="markers", name=name, marker=dict(size=13, color=color, symbol=sym)))
                mark(r.buy_date, "Your buy", "blue", "triangle-up"); mark(r.peak_date, "Peak (hindsight best exit)", "green", "star")
                mark(r.stop_exit_date, "Trailing-stop exit", "red", "x"); mark(r.ma_exit_date, "200-DMA break", "orange", "x")
                mark(r.best_add_date, "Lowest point (best add)", "purple", "triangle-down")
                st.plotly_chart(fig, use_container_width=True)
                st.write(f"- Peak on **{r.peak_date:%d %b %Y}**: your Rs {r.invested:,.0f} would have been Rs {r.peak_value:,.0f}; you now hold Rs {r.value_now:,.0f} (missed Rs {r.missed_vs_peak:,.0f}).")
                st.write(f"- Rule exit ({r.stop_rule}): " + (f"**{r.stop_exit_date:%d %b %Y}** at Rs {r.stop_exit_value:,.0f}." if pd.notna(r.stop_exit_date) else "not triggered - trend intact."))
                st.write("- 200-DMA break exit: " + (f"{r.ma_exit_date:%d %b %Y} at Rs {r.ma_exit_value:,.0f}." if pd.notna(r.ma_exit_date) else "no break after purchase."))
                st.write(f"- Lowest point after purchase: {r.best_add_date:%d %b %Y} ({r.best_add_drop_pct:.1f}% vs your buy). Adding there would have gained {r.gain_if_added_at_low_pct:.0f}% by now.")

with t4:
    if not rv.empty:
        bad_ = rv[rv.verdict.isin(["Wrong stock - replace", "Weak / watch", "Lagged the market"])]
        st.write("Same rupee amount, same buy date, invested in other large NSE stocks instead (hindsight comparison):")
        for r in (bad_ if len(bad_) else rv).itertuples():
            if not r.alts: continue
            st.markdown(f"**{r.symbol}** bought {r.buy_date:%d %b %Y} - Rs {r.invested:,.0f} is now Rs {r.value_now:,.0f} ({r.return_pct:.0f}%)")
            a = pd.DataFrame(r.alts); a["extra_vs_yours"] = a.value_now - r.value_now
            st.dataframe(a.round(1).rename(columns={"alt":"Alternative","value_now":"Value now","gain":"Gain","cagr_pct":"CAGR %","extra_vs_yours":"Extra vs your stock"}), use_container_width=True)
        agg = rv.copy(); agg["best_alt_value"] = agg.alts.map(lambda a: a[0]["value_now"] if a else None)
        st.plotly_chart(go.Figure([go.Bar(name="Your pick", x=agg.symbol+" "+agg.buy_date.dt.strftime("%b-%y"), y=agg.value_now),
                                   go.Bar(name="Best alternative", x=agg.symbol+" "+agg.buy_date.dt.strftime("%b-%y"), y=agg.best_alt_value)]).update_layout(barmode="group", title="Value today: your stock vs best alternative (Rs)"), use_container_width=True)
        st.caption("Picking the best performer afterwards is only possible in hindsight; it shows the cost of concentration and timing, not a repeatable strategy.")

with t5:
    funda = load_funda(tuple(an.UNIVERSE))
    top = an.future_screen(px, funda, 7)
    amt = st.number_input("Amount to invest (Rs)", 10000, 100000000, 100000, 10000)
    if top.empty: st.info("Not enough data.")
    else:
        st.write("Screen of large NSE stocks scored on 3-yr growth, 1-yr momentum, volatility, drawdown, ROE, debt, earnings growth, valuation and trend.")
        st.dataframe(top[["symbol","score","price","cagr_3y","ret_1y","vol","max_dd","roe","debt_eq","pe","why"]].round(2), use_container_width=True)
        st.plotly_chart(__import__("plotly.express").express.bar(top, x="symbol", y="score", title="Composite score"), use_container_width=True)
        n = min(5, len(top)); w = amt / n
        al = pd.DataFrame({"symbol": top.symbol[:n], "amount": w, "shares": (w / top.price[:n]).astype(int)})
        st.subheader(f"Illustrative equal-weight split of Rs {amt:,.0f}"); st.dataframe(al, use_container_width=True)
        st.caption("Rule-based screen on past data, not a recommendation. Diversify, consider index funds as the core, and consult a SEBI-registered adviser before investing.")
