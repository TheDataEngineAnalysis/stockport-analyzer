
import io, re
import pandas as pd
from datetime import date
from scipy.optimize import brentq

ALIASES = {
    "symbol": ["symbol","ticker","scrip","instrument","stock","trading symbol","company"],
    "buy_date": ["buy date","purchase date","date","trade date","bought on","buy_date"],
    "buy_price": ["buy price","avg price","average price","avg. cost","purchase price","traded price","buy_price"],
    "quantity": ["quantity","qty","qty.","shares","units"],
    "current_price": ["current price","ltp","cmp","last price","close price","current_price"],
}
SECTOR_RULES = [  # (sector, regex on symbol) - first match wins; overridden by master table
    ("Banking & Finance", r"BANK|HDFC|ICICI|SBIN|KOTAK|AXIS|BAJFIN|BAJAJFIN|CHOLA|SBILIFE"),
    ("IT", r"TCS|INFY|WIPRO|HCLTECH|TECHM|LTIM|MPHASIS|COFORGE"),
    ("Energy", r"RELIANCE|ONGC|NTPC|POWERGRID|BPCL|IOC|COALINDIA|ADANIGREEN"),
    ("Auto", r"MARUTI|TATAMOTORS|M&M|BAJAJ-AUTO|EICHERMOT|HEROMOTOCO|TVSMOTOR"),
    ("FMCG", r"HINDUNILVR|ITC|NESTLEIND|BRITANNIA|DABUR|TATACONSUM"),
    ("Pharma", r"SUNPHARMA|DRREDDY|CIPLA|DIVISLAB|LUPIN|APOLLOHOSP"),
    ("Metals & Mining", r"TATASTEEL|JSWSTEEL|HINDALCO|VEDL|SAIL"),
    ("Infra & Capital Goods", r"LT|ULTRACEMCO|ADANIPORTS|SIEMENS|ABB"),
]

def _norm(c): return re.sub(r"\s+"," ",str(c).strip().lower())

def map_columns(df):
    inv = {a: k for k, al in ALIASES.items() for a in al}
    ren = {c: inv[_norm(c)] for c in df.columns if _norm(c) in inv}
    df = df.rename(columns=ren)
    missing = [k for k in ALIASES if k not in df.columns]
    if missing: raise ValueError(f"Missing columns: {missing}. Found: {list(df.columns)}")
    return df[list(ALIASES) + [c for c in df.columns if c not in ALIASES]]

def clean(df):
    df = map_columns(df).copy()
    df["symbol"] = df["symbol"].astype(str).str.upper().str.replace(r"\.(NS|BO)$","",regex=True).str.strip()
    df["buy_date"] = pd.to_datetime(df["buy_date"], dayfirst=True, errors="coerce")
    for c in ["buy_price","quantity","current_price"]:
        df[c] = pd.to_numeric(df[c].astype(str).str.replace(r"[,\u20b9 ]","",regex=True), errors="coerce")
    bad = df[df[["buy_date","buy_price","quantity","current_price"]].isna().any(axis=1) | (df["quantity"]<=0)]
    good = df.drop(bad.index)
    return good.reset_index(drop=True), bad

def categorize(sym, sector_master=None):
    if sector_master and sym in sector_master: return sector_master[sym]
    for sector, pat in SECTOR_RULES:
        if re.search(pat, sym): return sector
    return "Other / Unclassified"

def xirr(cashflows):
    """cashflows: list of (date, amount); outflow negative."""
    cf = sorted(cashflows)
    if not (any(a<0 for _,a in cf) and any(a>0 for _,a in cf)): return None
    t0 = cf[0][0]
    f = lambda r: sum(a/(1+r)**((d-t0).days/365.0) for d,a in cf)
    try: return brentq(f, -0.9999, 1e4)
    except ValueError: return None

def enrich(df, today=None):
    today = pd.Timestamp(today or date.today())
    df = df.copy()
    df["invested"] = df.buy_price*df.quantity
    df["value"] = df.current_price*df.quantity
    df["pnl"] = df.value-df.invested
    df["abs_return_pct"] = df.pnl/df.invested*100
    df["days_held"] = (today-df.buy_date).dt.days.clip(lower=1)
    df["cagr_pct"] = ((df.value/df.invested)**(365/df.days_held)-1)*100
    df["sector"] = df.symbol.map(categorize)
    df["tax_bucket"] = df.days_held.map(lambda d: "LTCG (>12m)" if d>365 else "STCG (<=12m)")
    return df

def portfolio_summary(df, today=None):
    today = pd.Timestamp(today or date.today())
    inv, val = df.invested.sum(), df.value.sum()
    days = max((today-df.buy_date.min()).days,1)
    cfs = [(r.buy_date.date(), -r.invested) for r in df.itertuples()] + [(today.date(), val)]
    x = xirr(cfs)
    return dict(invested=inv, value=val, pnl=val-inv, abs_return_pct=(val/inv-1)*100,
                cagr_pct=((val/inv)**(365/days)-1)*100, xirr_pct=None if x is None else x*100)
