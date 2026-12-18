"""页面二：数据。所有下载 / 上传 / 自动更新 / 检查功能都在这里。"""
import os

import pandas as pd
import streamlit as st

import autoupdate
import config
import fetchers
import freshness
import loaders
import tushare_src as tsrc
from common import IDX_CODES, ETF_ALL, SEC_CODES, bump, render_freshness, run_job

st.title("数据中心")
st.caption(f"本地日线目录：`{config.DAILY_DIR}`　｜　自动下载缓存：`{config.CACHE_DIR}`（日线目录下的 cache 子文件夹）")
if config.DEMO:
    st.warning("演示模式：读写的是 data_demo/ 里的模拟数据。")
_mig = getattr(config, "CACHE_MIGRATION", None)
if _mig:
    if _mig.get("errors"):
        st.warning(f"缓存目录已改到 `{_mig['dst']}`，从旧位置 `{_mig['src']}` 复制时有 {len(_mig['errors'])} 个文件失败"
                   f"（已复制 {_mig['copied']} 个）。旧文件都还在；下次启动会再试一次。第一个错误：{_mig['errors'][0]}")
    elif _mig.get("copied"):
        st.info(f"缓存目录已改为 `{_mig['dst']}`。已把旧位置 `{_mig['src']}` 里的 {_mig['copied']} 个文件复制过来；"
                "旧文件没有删除，确认数据都在之后可以手动删掉旧的 data\\cache。")

# ───────────── 1. 新鲜度 ─────────────
st.subheader("1. 数据是不是最新？")
render_freshness(expanded=True, link=False)
with st.expander("扫描本地日线目录（个股日线整体最新到哪天）"):
    if st.button("开始扫描（读取每个文件的最后一行，几秒钟）"):
        sc = loaders.scan_local_dir()
        exp = freshness.expected_latest()
        if sc.empty:
            st.info("目录里没有找到日线文件。")
        else:
            dist = sc.groupby(sc["最后日期"].dt.strftime("%Y-%m-%d").fillna("无法读取")).size().rename("文件数")
            st.write(f"共 {len(sc)} 个文件；应有最新日期 **{exp.date() if exp is not None else '—'}**；"
                     f"最新日期分布（只列最近 15 个）：")
            st.dataframe(dist.sort_index(ascending=False).head(15), width="stretch")
            stale = sc[sc["最后日期"] < exp] if exp is not None else sc.iloc[0:0]
            if len(stale):
                st.warning(f"{len(stale)} 个文件落后于 {exp.date()}（可能是停牌/退市，或需要点 ⑥ 更新）")
                st.dataframe(stale.sort_values("最后日期").head(50), hide_index=True, width="stretch")

# ───────────── 2. 一键更新 ─────────────
st.subheader("2. 一键更新")
set_ = autoupdate.load_settings()
with st.container(border=True):
    c1, c2, c3, c4, c5 = st.columns([2, 1, 1, 1.3, 1.5])
    backfill = c2.number_input("首次回补交易日数", 5, 1500, int(set_["backfill"]), key="backfill",
                               help="日常保持 60 即可。要给「🧮 加权评分」补长历史，用下面「评分用数据」里的深度回补，不要改这里")
    inc_sector = c3.checkbox("含板块个股日线", set_["include_sector"], key="inc_sector")
    inc_cons = c4.checkbox("含成分股日线(免费源慢)", set_["include_cons"], key="inc_cons",
                           help="免费源逐只下载约1800只很慢。配置了 Tushare token 时由「⑥ 本地个股日线」按日批量覆盖，无需勾选")
    inc_local = c5.checkbox("含⑥本地个股日线(追加)", set_["include_local"], key="inc_local",
                            help="仅在配置了 Tushare token 时生效：把你日线目录里的个股日线补到最新")
    if c1.button("🔄 更新全部数据", type="primary", width="stretch"):
        autoupdate.save_settings({"backfill": int(backfill), "include_sector": inc_sector,
                                  "include_cons": inc_cons, "include_local": inc_local})
        run_job("更新全部数据", lambda p: fetchers.update_all(int(backfill), inc_sector, inc_cons, inc_local, p))

if "last_log" in st.session_state:
    t, lg = st.session_state["last_log"]
    with st.expander(f"最近一次更新日志：{t}", expanded=True):
        st.text("\n".join(lg))
    hist = st.session_state.get("log_hist", {})
    if len(hist) > 1:
        with st.expander("各步骤最近一次日志"):
            for k, v in hist.items():
                st.markdown(f"**{k}**")
                st.text("\n".join(v))
with st.expander("历史更新日志（含自动更新 / 计划任务的运行记录）"):
    st.text(autoupdate.read_log_tail(80) or "还没有记录")

# ───────────── 3. 单独下载 ─────────────
st.subheader("3. 单独下载（增量，均按交易日）")
b = st.columns(3)
if b[0].button("① 融资融券（个股明细）", width="stretch"):
    run_job("① 融资融券", lambda p: fetchers.download_margin(int(backfill), p))
if b[1].button("② 期指（持仓排名 + 合约日行情）", width="stretch"):
    run_job("② 期指", lambda p: fetchers.download_futures(int(backfill), p))
if b[2].button("③ 四大指数日线 IF/IH/IC/IM", width="stretch"):
    run_job("③ 四大指数日线", lambda p: fetchers.download_prices("③", progress=p))
b = st.columns(3)
if b[0].button("④ ETF + 板块个股日线 + ETF份额", width="stretch"):
    run_job("④ ETF/个股", lambda p: fetchers.download_prices("④", inc_sector, inc_cons, progress=p)
            + fetchers.incremental_update("etf_shares", int(backfill)))
if b[1].button("⑤ 外资代理（A50/USDCNH/AH溢价/美债中债10Y）", width="stretch"):
    run_job("⑤ 外资代理", lambda p: fetchers.download_proxies(p))
if b[2].button("⑥ 本地个股日线批量更新（Tushare）", width="stretch",
               help="按交易日一次取全市场，把你日线目录里每只股票补到最新（追加）"):
    run_job("⑥ 本地个股日线", lambda p: fetchers.download_local_stocks(p))
if st.button("指数成分股名单（融资买入占比需要）"):
    run_job("指数成分股", lambda p: fetchers.update_index_cons())
d_cols = st.columns(2)
if d_cols[0].button("⑦ 全A平均股价（增量补齐最新）", width="stretch"):
    run_job("⑦ 全A平均股价", lambda p: fetchers.download_market_avg(int(backfill), full_history=False, progress=p))
if d_cols[1].button("⑦ 全A平均股价（历史回补至 2019）", width="stretch"):
    run_job("⑦ 全A平均股价历史回补", lambda p: fetchers.download_market_avg(full_history=True, progress=p))

# ───────────── 3b. 评分用数据 ─────────────
st.subheader("3b. 评分用数据（「🧮 加权评分」需要长历史）")
with st.container(border=True):
    st.caption("百分位用过去 250 个交易日，再加动量窗口和预热，融资融券 / 期指 / ETF份额至少要有 **约 500 个交易日**，建议 750（≈3年）。"
               "指数 / ETF / 个股日线和外资代理本来就是从 2019 年起的长历史，不用重补。已有的日期自动跳过，可以随时中断、下次接着补。"
               "Tushare 每分钟 42 次的话，750 天大约 1 小时（融资 1 次 + 期指 2 次 / 天）；这个按钮不会改上面的日常回补天数。")
    e1, e2 = st.columns(2)
    deep_days = e1.number_input("深度回补交易日数", 120, 1500, int(config.SCORE["deep_backfill_days"]), step=50, key="deep_days")
    if e1.button("📚 评分用深度回补（融资融券 / 期指 / ETF份额）", width="stretch"):
        run_job("评分用深度回补", lambda p: fetchers.deep_backfill(int(deep_days), p))
    lend_days = e2.number_input("补融券字段：最近多少个交易日", 20, 1500, 260, step=20, key="lend_days",
                                help="旧数据没有融券三列（余额/余量/卖出量），或只含深市的融券余额（免费源的沪市明细没有余额，要有 Tushare token 才补得全）。融券只用于展示，不进评分，不补也不影响评分")
    if e2.button("补齐融券字段（只重抓缺融券的日期）", width="stretch"):
        run_job("补齐融券字段", lambda p: fetchers.refetch_margin_lending(int(lend_days), p))

# ───────────── 4. 自动更新 ─────────────
st.subheader("4. 自动更新（每个交易日）")
with st.container(border=True):
    a1, a2, a3 = st.columns([1.2, 1, 1])
    auto_on = a1.toggle("收盘后首次打开网页时自动更新", set_["auto_update"], key="auto_on",
                        help="仅在：今天是交易日 + 已过截止时间 + 核心数据落后 时触发；失败后隔一段时间才会重试")
    h, m = freshness.parse_cutoff(set_["cutoff"])
    cut = a2.time_input("截止时间（之后才算当日数据已齐）", pd.Timestamp(2000, 1, 1, h, m).time(), key="auto_cut")
    retry = a3.number_input("失败后重试间隔(分钟)", 5, 240, int(set_["retry_minutes"]), key="auto_retry")
    new_set = {"auto_update": bool(auto_on), "cutoff": cut.strftime("%H:%M"), "retry_minutes": int(retry)}
    if any(set_[k] != v for k, v in new_set.items()):
        autoupdate.save_settings(new_set)
    stt = autoupdate.load_state()
    st.caption(f"上次尝试：{stt.get('last_attempt', '无')}　｜　上次成功：{stt.get('last_success', '无')}　｜　"
               f"{st.session_state.get('auto_status', '本次会话尚未检查')}")
    if st.button("现在按自动更新规则检查一次"):
        go, why = autoupdate.should_run()
        st.write(("会更新：" if go else "不会更新：") + why)
    st.markdown("**网页关着时也要每天自动更新** → 用 Windows 计划任务运行 `auto_update.py`"
                "（每个工作日 18:00，非交易日/已最新会自动跳过）。在 PowerShell 里执行下面这一行创建任务：")
    st.code(autoupdate.schtasks_command() + "\n\n" + autoupdate.schtasks_morning_command(), language="powershell")
    st.caption("上面两条：①「AStockAutoUpdate」每个工作日 18:00 完整更新；②「AStockMorningUpdate」每个工作日 07:00 起每 30 分钟检查一次、到 12:00 为止，"
               "只补融资融券 + ETF份额（交易所约 08:30–09:00 才披露，所以 07:00 先试、之后重试），数据齐了就自动跳过。"
               "电脑需要在这些时间开机且未休眠；要让它能唤醒电脑，到「任务计划程序」里勾选「唤醒计算机以运行此任务」。")
    st.caption("计划任务读不到你终端里的环境变量，Tushare token 请在下面「数据源」里点「保存到本地文件」。"
               "手动试跑：`python auto_update.py --force`。")

# ───────────── 5. 数据源 / token ─────────────
st.subheader("5. 数据源 / Tushare")
with st.container(border=True):
    _tok, _src = tsrc.token_source()
    if _tok:
        st.caption(f"✅ 已检测到 Tushare token（来自 {_src}）")
        if _src and os.path.abspath(_src) == os.path.abspath(config.LEGACY_TOKEN_FILE):
            st.caption(f"token 现在默认放在 `{config.TOKEN_FILE}`（日线目录下，一行文字即可）。"
                       "项目里的旧 tushare_token.txt 仍然有效；想统一的话把它复制过去，或在下面重新点「保存到本地文件」。")
    else:
        st.caption(f"未配置 token：只使用免费源（东财/新浪，网络不稳时会失败）。token 文件放在 `{config.TOKEN_FILE}`。")
    k1, k2 = st.columns([2, 1])
    tok = k1.text_input("Tushare token", type="password", placeholder="粘贴后点右侧按钮")
    if k2.button("仅本次使用", disabled=not tok):
        os.environ["TUSHARE_TOKEN"] = tok.strip()
        tsrc.reset()
        bump()
        st.rerun()
    if k2.button("保存到本地文件", disabled=not tok, help="保存到日线目录下的 token 文件（不在项目目录里，不会被提交到 GitHub）"):
        tsrc.save_token(tok)
        bump()
        st.rerun()
    labels = {"自动：有 token 优先 Tushare，失败再用免费源": "auto", "仅免费源": "free", "仅 Tushare": "tushare"}
    pick = st.radio("数据源", list(labels), index=list(labels.values()).index(config.SOURCE), key="src_pick", horizontal=True)
    config.SOURCE = labels[pick]
    config.TUSHARE_CALLS_PER_MIN = int(st.number_input("Tushare 每分钟调用上限", 5, 5000,
                                                      min(max(int(config.TUSHARE_CALLS_PER_MIN), 5), 5000),
                                                      help="你的 daily 接口上限 50 次/分，默认 42 留余量"))
    if tsrc.available() and st.button("自检 Tushare 接口（权限/字段）"):
        with st.spinner("逐个接口测试中…"):
            st.dataframe(tsrc.self_check(), hide_index=True, width="stretch")

# ───────────── 6. 检查 / 导入 / 导出 ─────────────
st.subheader("6. 检查、导入、导出")
with st.expander("数据对齐检查（颗粒度）"):
    if st.button("运行对齐检查"):
        st.dataframe(fetchers.alignment_report(), hide_index=True, width="stretch")
with st.expander("数据健康检查"):
    st.dataframe(fetchers.health(), hide_index=True, width="stretch")
    miss = [c for c in IDX_CODES + ETF_ALL + SEC_CODES if not loaders.has_local(c)]
    st.write(f"本地缺日线的代码({len(miss)})：", ", ".join(miss) if miss else "无")
    if st.button("重新扫描本地日线目录"):
        bump()
        st.rerun()
with st.expander("手动导入（官网下载的文件）"):
    IMPORT_KINDS = {"期指持仓排名(中金所)": "cffex_rank", "期指日行情(基差用)": "cffex_daily",
                    "融资融券明细(交易所)": "margin", "ETF份额(上交所)": "etf_shares"}
    kind = st.selectbox("文件类型", list(IMPORT_KINDS.keys()) + ["指数成分股(中证官网)"])
    d_in = st.date_input("数据日期", pd.Timestamp.today()) if kind != "指数成分股(中证官网)" else None
    icode = st.selectbox("指数", IDX_CODES) if kind == "指数成分股(中证官网)" else None
    files = st.file_uploader("选择文件(csv/xlsx，可多选)", accept_multiple_files=True)
    if files and st.button("导入"):
        key = IMPORT_KINDS.get(kind, "index_cons")
        for f in files:
            try:
                st.write(fetchers.import_file(key, f.name, f.getvalue(), icode if key == "index_cons" else d_in))
            except Exception as e:  # noqa
                st.error(f"{f.name}: {e}")
        bump()
with st.expander("导出标准化 CSV（程序读取的格式）"):
    name = st.selectbox("数据集", list(fetchers.SCHEMAS.keys()))
    df_x = fetchers.read_ds(name)
    st.caption(f"{len(df_x):,} 行；列：{', '.join(df_x.columns)}")
    if len(df_x):
        st.download_button("下载 CSV", df_x.to_csv(index=False).encode("utf-8-sig"), f"{name}.csv", "text/csv")
    st.caption("日线类按代码保存在 缓存目录/px/ 下（指数为 index_代码.csv），格式 date,open,high,low,close,volume,amount。")
