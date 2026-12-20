
import re
import pandas as pd
from datetime import date
from collections import deque, defaultdict
from scipy.optimize import brentq

TRADE_COLS = ["symbol","isin","trade_date","exchange","segment","series","trade_type",
              "auction","quantity","price","trade_id","order_id","order_execution_time"]
REQUIRED = ["symbol","trade_date","trade_type","quantity","price"]

ALIASES = {
    "symbol": ["symbol","ticker","scrip","instrument","trading symbol"],
    "isin": ["isin"],
    "trade_date": ["trade_date","trade date","date","buy date","purchase date"],
    "exchange": ["exchange"],
    "segment": ["segment"],
    "series": ["series"],
    "trade_type": ["trade_type","trade type","type","buy/sell","side"],
    "auction": ["auction"],
    "quantity": ["quantity","qty","qty.","shares","units"],
    "price": ["price","trade price","buy price","avg price","average price"],
    "trade_id": ["trade_id","trade id"],
    "order_id": ["order_id","order id"],
    "order_execution_time": ["order_execution_time","order execution time","execution time"],
    "current_price": ["current_price","current price","ltp","cmp"],
}
SECTOR_RULES = [
    ("Banking & Finance", r"BANK|HDFC|ICICI|SBIN|KOTAK|AXIS|BAJFIN|BAJAJFIN|CHOLA|SBILIFE"),
    ("IT", r"TCS|INFY|WIPRO|HCLTECH|TECHM|LTIM|MPHASIS|COFORGE"),
    ("Energy", r"RELIANCE|ONGC|NTPC|POWERGRID|BPCL|IOC|COALINDIA|ADANIGREEN"),
    ("Auto", r"MARUTI|TATAMOTORS|M&M|BAJAJ-AUTO|EICHERMOT|HEROMOTOCO|TVSMOTOR"),
    ("FMCG", r"HINDUNILVR|^ITC$|NESTLEIND|BRITANNIA|DABUR|TATACONSUM"),
    ("Pharma", r"SUNPHARMA|DRREDDY|CIPLA|DIVISLAB|LUPIN|APOLLOHOSP"),
    ("Metals & Mining", r"TATASTEEL|JSWSTEEL|HINDALCO|VEDL|SAIL"),
    ("Infra & Capital Goods", r"^LT$|ULTRACEMCO|ADANIPORTS|SIEMENS|ABB"),
]

def _norm(c): return re.sub(r"\s+"," ",str(c).strip().lower())

def map_columns(df):
    inv = {_norm(a): k for k, al in ALIASES.items() for a in al}
    df = df.rename(columns={c: inv[_norm(c)] for c in df.columns if _norm(c) in inv})
    missing = [k for k in REQUIRED if k not in df.columns]
    if missing: raise ValueError(f"Missing required columns: {missing}. Found: {list(df.columns)}")
    for c in TRADE_COLS:
        if c not in df.columns: df[c] = pd.NA
    return df

def clean(df):
    df = map_columns(df).copy()
    df["symbol"] = df["symbol"].astype(str).str.upper().str.replace(r"\.(NS|BO)$","",regex=True).str.strip()
    d_iso = pd.to_datetime(df["trade_date"], format="ISO8601", errors="coerce")
    df["trade_date"] = d_iso.fillna(pd.to_datetime(df["trade_date"], dayfirst=True, errors="coerce", format="mixed"))
    df["order_execution_time"] = pd.to_datetime(df["order_execution_time"], errors="coerce")
    df["trade_type"] = df["trade_type"].astype(str).str.strip().str.lower().map(
        lambda x: "buy" if x.startswith(("b","buy")) else ("sell" if x.startswith("s") else None))
    for c in ["quantity","price"]:
        df[c] = pd.to_numeric(df[c].astype(str).str.replace(r"[,\u20b9 ]","",regex=True), errors="coerce")
    if "current_price" in df.columns:
        df["current_price"] = pd.to_numeric(df["current_price"], errors="coerce")
    badmask = df[REQUIRED].isna().any(axis=1) | (df["quantity"] <= 0) | (df["price"] <= 0)
    good = df[~badmask].copy()
    good["_ord"] = good["order_execution_time"].fillna(good["trade_date"])
    good = good.sort_values(["trade_date","_ord"]).drop(columns="_ord").reset_index(drop=True)
    return good, df[badmask]

def dedupe(df):
    """Drop repeated uploads of the same trade (by trade_id when available)."""
    has_id = df["trade_id"].notna()
    return pd.concat([df[has_id].drop_duplicates(subset=["trade_id"]), df[~has_id]]).sort_values("trade_date").reset_index(drop=True)

def fifo_lots(trades):
    """Match sells to earliest buys. Returns (open_lots_df, realized_df)."""
    books, realized = defaultdict(deque), []
    for t in trades.itertuples():
        if t.trade_type == "buy":
            books[t.symbol].append([t.trade_date, t.quantity, t.price, t.isin, t.exchange])
        else:
            qty = t.quantity
            while qty > 0 and books[t.symbol]:
                lot = books[t.symbol][0]
                m = min(qty, lot[1])
                realized.append(dict(symbol=t.symbol, buy_date=lot[0], sell_date=t.trade_date, quantity=m,
                                     buy_price=lot[2], sell_price=t.price, pnl=(t.price-lot[2])*m,
                                     holding_days=(t.trade_date-lot[0]).days))
                lot[1] -= m; qty -= m
                if lot[1] <= 1e-9: books[t.symbol].popleft()
    rows = [dict(symbol=s, buy_date=l[0], quantity=l[1], buy_price=l[2], isin=l[3], exchange=l[4])
            for s, q in books.items() for l in q]
    return pd.DataFrame(rows), pd.DataFrame(realized)

def categorize(sym, sector_master=None):
    if sector_master and sym in sector_master: return sector_master[sym]
    for sector, pat in SECTOR_RULES:
        if re.search(pat, sym): return sector
    return "Other / Unclassified"

def xirr(cashflows):
    cf = sorted(cashflows)
    if not (any(a<0 for _,a in cf) and any(a>0 for _,a in cf)): return None
    t0 = cf[0][0]
    f = lambda r: sum(a/(1+r)**((d-t0).days/365.0) for d,a in cf)
    try: return brentq(f, -0.9999, 1e4)
    except ValueError: return None

def enrich(lots, prices, today=None):
    """lots: open lots; prices: dict symbol -> current price."""
    today = pd.Timestamp(today or date.today())
    df = lots.copy()
    df["current_price"] = df.symbol.map(prices)
    df["invested"] = df.buy_price*df.quantity
    df["value"] = df.current_price*df.quantity
    df["pnl"] = df.value-df.invested
    df["abs_return_pct"] = df.pnl/df.invested*100
    df["days_held"] = (today-df.buy_date).dt.days.clip(lower=1)
    df["cagr_pct"] = ((df.value/df.invested)**(365/df.days_held)-1)*100
    df["sector"] = df.symbol.map(categorize)
    df["tax_bucket"] = df.days_held.map(lambda d: "LTCG (>12m)" if d>365 else "STCG (<=12m)")
    return df

def portfolio_summary(trades, open_df, realized, today=None):
    today = pd.Timestamp(today or date.today())
    inv, val = open_df.invested.sum(), open_df.value.sum()
    days = max((today-open_df.buy_date.min()).days, 1)
    cfs = [(t.trade_date.date(), -t.quantity*t.price if t.trade_type=="buy" else t.quantity*t.price)
           for t in trades.itertuples()] + [(today.date(), val)]
    x = xirr(cfs)
    rp = realized.pnl.sum() if len(realized) else 0.0
    return dict(invested=inv, value=val, unrealized_pnl=val-inv, realized_pnl=rp,
                abs_return_pct=(val/inv-1)*100 if inv else 0,
                cagr_pct=((val/inv)**(365/days)-1)*100 if inv else 0,
                xirr_pct=None if x is None else x*100)
