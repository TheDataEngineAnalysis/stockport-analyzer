
import numpy as np, pandas as pd

UNIVERSE = ["RELIANCE","TCS","HDFCBANK","ICICIBANK","INFY","BHARTIARTL","ITC","LT","SBIN","KOTAKBANK",
 "AXISBANK","HINDUNILVR","BAJFINANCE","MARUTI","SUNPHARMA","TITAN","ASIANPAINT","ULTRACEMCO","NTPC",
 "POWERGRID","M&M","TATASTEEL","HCLTECH","NESTLEIND","TRENT","ADANIPORTS","COALINDIA","DRREDDY",
 "CIPLA","EICHERMOT","BAJAJ-AUTO","HINDALCO","JSWSTEEL","TECHM","APOLLOHOSP"]
BENCH = "^NSEI"
STOPS = {"Short term (<1 yr)": 0.10, "Medium term (1-3 yrs)": 0.15, "Long term (3+ yrs)": 0.25}

def tk(sym): return sym if sym.startswith("^") else sym + ".NS"

def at_or_after(s, d):
    s = s.dropna(); s = s[s.index >= pd.Timestamp(d)]
    return (s.index[0], s.iloc[0]) if len(s) else (None, None)

def at_or_before(s, d):
    s = s.dropna(); s = s[s.index <= pd.Timestamp(d)]
    return (s.index[-1], s.iloc[-1]) if len(s) else (None, None)

def lot_review(px, bench, sym, buy_date, invested, stop):
    s = px[sym].dropna()
    d0, base = at_or_after(s, buy_date)
    if d0 is None: return None
    path = s[s.index >= d0] / base
    last = path.iloc[-1]
    runmax = path.cummax(); dd = path / runmax - 1
    peak_d, peak = path.idxmax(), path.max()
    trig = dd[(dd <= -stop) & (runmax >= 1.0)]
    stop_d = trig.index[0] if len(trig) else None
    ma = s.rolling(200).mean(); above = (s > ma)
    cross = above.shift(1, fill_value=False) & ~above & (s.index > d0) & ma.notna()
    ma_d = cross[cross].index[0] if cross.any() else None
    low_d, low = path.idxmin(), path.min()
    b0 = at_or_after(bench.dropna(), d0)[1]; bret = bench.dropna().iloc[-1] / b0 - 1
    ret = last - 1; alpha = ret - bret
    if ret > 0 and alpha > 0.0: verdict = "Good hold"
    elif ret > 0: verdict = "Lagged the market"
    elif alpha < -0.05: verdict = "Wrong stock - replace"
    else: verdict = "Weak / watch"
    def val(r): return invested * r
    return dict(symbol=sym, buy_date=d0, invested=invested, value_now=val(last), pnl=val(last) - invested,
        return_pct=ret * 100, nifty_return_pct=bret * 100, alpha_pct=alpha * 100, verdict=verdict,
        peak_date=peak_d, peak_value=val(peak), missed_vs_peak=val(peak) - val(last),
        stop_exit_date=stop_d, stop_exit_value=val(path[stop_d] * (1 if stop_d is None else 1)) if stop_d is not None else None,
        stop_rule=f"{int(stop*100)}% trailing stop",
        ma_exit_date=ma_d, ma_exit_value=val(path[ma_d]) if ma_d is not None else None,
        best_add_date=low_d, best_add_drop_pct=(low - 1) * 100, gain_if_added_at_low_pct=(last / low - 1) * 100)

def realized_review(px, sym, buy_date, sell_date, qty, buy_price, sell_price):
    s = px[sym].dropna() if sym in px else None
    if s is None or s.empty: return None
    _, a = at_or_before(s, sell_date)
    after = s.iloc[-1] / a - 1 if a else np.nan
    sub = s[(s.index >= pd.Timestamp(buy_date)) & (s.index <= pd.Timestamp(sell_date))]
    best = sub.max() / sub.iloc[0] - 1 if len(sub) else np.nan
    got = sell_price / buy_price - 1
    return dict(symbol=sym, sell_date=sell_date, realized_return_pct=got * 100,
                best_possible_pct=best * 100, price_move_after_sell_pct=after * 100)

def alternatives(px, buy_date, invested, exclude, top=3, cands=None):
    cands = [c for c in (cands or UNIVERSE) if c != exclude and c in px.columns]
    out = []
    for c in cands:
        s = px[c].dropna(); d0, b = at_or_after(s, buy_date)
        if d0 is None or (d0 - pd.Timestamp(buy_date)).days > 10: continue
        r = s.iloc[-1] / b
        years = max((s.index[-1] - d0).days / 365.0, 1 / 365)
        out.append(dict(alt=c, value_now=invested * r, gain=invested * (r - 1), cagr_pct=(r ** (1 / years) - 1) * 100))
    return sorted(out, key=lambda x: -x["value_now"])[:top]

def fundamentals_row(info):
    g = lambda k: info.get(k) if isinstance(info, dict) else None
    return dict(roe=g("returnOnEquity"), debt_eq=g("debtToEquity"), rev_growth=g("revenueGrowth"),
                earn_growth=g("earningsGrowth"), pe=g("trailingPE"), margin=g("profitMargins"),
                sector=g("sector"), name=g("shortName"))

def future_screen(px, funda, top=5):
    rows = []
    for c in UNIVERSE:
        if c not in px.columns: continue
        s = px[c].dropna()
        if len(s) < 260: continue
        yrs = min(3, (s.index[-1] - s.index[0]).days / 365)
        n3 = s[s.index >= s.index[-1] - pd.Timedelta(days=int(365 * yrs))]
        r = n3.pct_change().dropna()
        row = dict(symbol=c, cagr_3y=((n3.iloc[-1] / n3.iloc[0]) ** (1 / yrs) - 1) * 100,
                   ret_1y=(s.iloc[-1] / s.iloc[-253] - 1) * 100, vol=r.std() * np.sqrt(252) * 100,
                   max_dd=(n3 / n3.cummax() - 1).min() * 100,
                   above_200dma=bool(s.iloc[-1] > s.rolling(200).mean().iloc[-1]), price=s.iloc[-1])
        row.update(funda.get(c, {})); rows.append(row)
    d = pd.DataFrame(rows)
    if d.empty: return d
    rk = lambda col, asc=True: d[col].astype(float).rank(pct=True, ascending=asc).fillna(0.5)
    d["score"] = (0.20 * rk("cagr_3y") + 0.10 * rk("ret_1y") + 0.15 * rk("vol", False) + 0.10 * rk("max_dd")
        + 0.15 * rk("roe") + 0.10 * rk("debt_eq", False) + 0.10 * rk("earn_growth") + 0.05 * rk("rev_growth")
        + 0.05 * rk("pe", False)) * 100
    d["why"] = d.apply(why, axis=1)
    return d.sort_values("score", ascending=False).head(top).reset_index(drop=True)

def why(r):
    p = []
    p.append(f"3-yr CAGR {r.cagr_3y:.0f}%")
    if pd.notna(r.get("roe")): p.append(f"ROE {r['roe']*100:.0f}%")
    if pd.notna(r.get("debt_eq")): p.append("low debt" if r["debt_eq"] < 50 else f"debt/equity {r['debt_eq']:.0f}")
    if pd.notna(r.get("earn_growth")): p.append(f"earnings growth {r['earn_growth']*100:.0f}%")
    if pd.notna(r.get("pe")): p.append(f"P/E {r['pe']:.0f}")
    p.append(f"volatility {r.vol:.0f}%")
    p.append("trading above 200-DMA" if r.above_200dma else "below 200-DMA (weak trend)")
    return "; ".join(p)
