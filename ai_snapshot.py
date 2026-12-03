"""把本地缓存的因子指标整理成给 AI 的 JSON 快照。计算全部复用 analytics.py，口径与「指数分析」页一致。"""
import json

import numpy as np
import pandas as pd

import analytics as an
import config
import fetchers
import freshness
import loaders


def _clean(x):
    if isinstance(x, dict):
        return {str(k): _clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_clean(v) for v in x]
    if isinstance(x, (bool, np.bool_)):
        return bool(x)
    if isinstance(x, (pd.Timestamp,)):
        return str(x.date())
    if isinstance(x, (float, np.floating)):
        return None if not np.isfinite(x) else round(float(x), 5)
    if isinstance(x, np.integer):
        return int(x)
    return x


def _last(df):
    return df.iloc[-1].to_dict() if df is not None and len(df) else None


def build(index_name: str) -> str:
    info = config.INDEXES[index_name]
    bench = loaders.load_price(config.INDEXES[config.BENCH]["code"])
    px = loaders.load_price(info["code"])
    if px is None or bench is None:
        raise ValueError("缺少指数日线，请先到「数据」页更新")
    close, bench_close = px["close"].dropna(), bench["close"].dropna()
    asof = close.index[-1]

    def_codes = [c for s in config.SECTORS.values() if s["role"] == "defensive" for c, _ in s["stocks"]]
    sec = loaders.load_panel(def_codes, adjust="qfq")
    sec = sec[sec.index <= asof] if len(sec) else sec
    curve = an.basket_curve(sec.dropna(how="all"), def_codes) if len(sec) else pd.Series(dtype=float)
    style = an.sector_style_series(sec, def_codes, bench_close, asof) if len(sec) else pd.DataFrame()
    proxy = fetchers.read_ds("proxy_daily")
    cb = an.cross_border_analysis(proxy, bench_close, curve, asof) if len(proxy) else {}

    etfs = config.ETF_GROUPS[index_name]
    shares = fetchers.read_ds("etf_shares")
    flow = aum = None
    etf_ind, etf_sig = None, pd.DataFrame()
    if len(shares):
        flow, aum = an.etf_flow_wide(shares, loaders.load_panel(etfs))
        etf_ind = an.etf_group_indicators(flow, aum, loaders.load_panel(etfs, "amount"), etfs, asof)
        etf_sig = an.etf_factor_series(an.etf_group_norm_series(flow, aum, etfs, asof))

    margin, cons = fetchers.read_ds("margin"), fetchers.read_ds("index_cons")
    mg = pd.DataFrame()
    codes = cons.loc[cons["index_code"] == info["code"], "code"].tolist() if len(cons) else []
    if codes and len(margin):
        mg = an.margin_group(margin, codes, loaders.load_panel(codes, "amount", tail=500))
    mg_sig = an.margin_factor_series(mg, asof) if len(mg) else pd.DataFrame()

    rank, daily = fetchers.read_ds("cffex_rank"), fetchers.read_ds("cffex_daily")
    hedge, basis, fut_sig, positions = pd.DataFrame(), pd.DataFrame(), pd.Series(dtype=float), None
    if len(rank):
        tot = an.rank_totals(rank, info["fut"])
        tot = tot[tot.index <= asof]
        if len(tot):
            positions = tot.iloc[-1].to_dict()
            ef = an.etf_group_flow_series(flow, etfs) if flow is not None else pd.Series(dtype=float, index=pd.DatetimeIndex([]))
            dbal = mg["dbal"] if len(mg) else pd.Series(dtype=float, index=pd.DatetimeIndex([]))
            hedge, _ = an.aligned_hedge_frame(tot, close, info["mult"], ef, dbal, config.HEDGE, asof)
            basis = an.basis_series(daily, close, info["fut"]) if len(daily) else pd.DataFrame()
            var = daily[daily["variety"] == info["fut"]] if len(daily) else pd.DataFrame()
            fut_sig = an.futures_factor_series(hedge, basis, var, close, asof)

    overview = an.overview_index_history(close, style, etf_sig, fut_sig, mg_sig, cb,
                                         is_sse50=info["code"] == "000016", asof=asof)
    basis = basis[basis.index <= asof] if len(basis) else basis

    snap = {
        "target": index_name, "index_code": info["code"], "as_of": asof,
        "units": "returns and ratios are decimals; money in 亿元 unless stated",
        "score_legend": "f1 defensive style, f2 ETF flow, f3 futures, f4 margin, f5 moving average, "
                        "f6 cross-border; +1 bullish, 0 neutral, -1 bearish, null missing",
        "factor_scores_last_5_days": {str(i.date()): r.to_dict() for i, r in overview.tail(5).iterrows()},
        "index_returns": an.period_returns(close, asof),
        "moving_average": an.ma_status(close, asof),
        "etf_flow": etf_ind, "margin": an.margin_summary(mg, asof) if len(mg) else None,
        "futures_top20_positions": positions, "futures_hedge": _last(hedge), "futures_basis": _last(basis),
        "defensive_vs_benchmark": _last(style),
        "cross_border_latest": _last(cb.get("panel")),
        "cross_border_indicators": cb["meta"].to_dict("records") if cb else None,
        "data_freshness": [
            {"data": r["数据"], "latest": None if pd.isna(r["最新日期"]) else str(pd.Timestamp(r["最新日期"]).date()),
             "status": r["状态"]} for _, r in freshness.collect().iterrows()],
    }
    return json.dumps(_clean(snap), ensure_ascii=False, indent=1, default=str)
