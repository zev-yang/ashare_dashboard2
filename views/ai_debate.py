"""页面：多 AI 辩论。提示词面板 → 数据（四大指数一起）→ 独立分析 → 交叉辩论 → 计票结论。
切换到别的页面再回来，内容仍在；辩论在后台线程运行，离开页面不会中断。"""
from datetime import datetime

import pandas as pd
import streamlit as st

import ai_debate as ad
import ai_snapshot

LABEL = {"bullish": "🔴 看多", "bearish": "🟢 看空", "neutral": "⚪ 中性",
         "no_consensus": "🟡 无多数结论", "insufficient": "有效票不足"}

st.title("🤝 多 AI 辩论分析")
st.warning(ad.RISK_STATEMENT)

# ───────────── 页面缓存 ─────────────
# Streamlit 离开页面时会清掉控件的值，所以另存一份：ad_store 同时写入本地草稿文件；API key 只放内存。
if "ad_store" not in st.session_state:
    st.session_state["ad_store"] = ad.load_draft()
    st.session_state["ad_keys"] = {}
store = st.session_state["ad_store"]
keys = st.session_state["ad_keys"]


def keep(box, name, wkey, default):
    """控件参数：控件被清掉后用 box 里的值恢复；用户每次修改都写回 box 并存草稿。"""
    if wkey not in st.session_state:
        st.session_state[wkey] = box.get(name, default)

    def remember():
        box[name] = st.session_state[wkey]
        ad.save_draft(store)

    return {"key": wkey, "on_change": remember}


def set_data(text, note):
    store["data"], store["data_note"] = text, note
    st.session_state["adw_data"] = text
    ad.save_draft(store)


def sync():
    try:
        text, missing = ai_snapshot.build()
    except Exception as e:  # noqa
        st.session_state["ad_sync_error"] = str(e)
        return
    st.session_state.pop("ad_sync_error", None)
    note = f"从看板同步于 {datetime.now():%Y-%m-%d %H:%M}"
    set_data(text, note + (f"；缺少：{'、'.join(missing)}" if missing else ""))


def data_edited():
    store["data"] = st.session_state["adw_data"]
    if store["data_note"] and "手动修改" not in store["data_note"]:
        store["data_note"] += "（之后手动修改过）"
    ad.save_draft(store)


def reset_template():
    store["template"] = st.session_state["adw_template"] = ad.DEFAULT_TEMPLATE
    ad.save_draft(store)


# ───────────── ① 提示词面板 ─────────────
st.subheader("① 提示词框架 (Prompt panel)")
if store["template"] is None:
    store["template"] = ad.load_template()
with st.expander("编辑固定分析框架 / 辩论规则"):
    st.text_area("每次分析都会自动附加", height=420, **keep(store, "template", "adw_template", ""))
    a, b = st.columns(2)
    if a.button("💾 保存模板"):
        ad.save_template(store["template"])
        st.success("已保存")
    b.button("恢复默认（不覆盖已保存文件）", on_click=reset_template)
    st.caption(f"当前版本号 {ad.template_version(store['template'])}。四大指数联合分析要求、风险声明和结论格式由程序固定追加。")

# ───────────── ② 数据 ─────────────
st.subheader("② 量化数据（四大指数一起分析）")
st.button("📥 从本看板同步全部数据", on_click=sync)
st.caption("包含：四大指数的 7 因子及历史、加权评分（百分位 + 近期变化 + 不同权重，短 / 中期两个周期）、均线、ETF资金、融资融券、期指持仓与席位、回测统计；避险 / 防御板块及成分个股、"
           "参考ETF；跨境资金与利率、美元兑人民币、外资代理指数、平均股价、数据时效。")
if st.session_state.get("ad_sync_error"):
    st.error(f"同步失败：{st.session_state['ad_sync_error']}")
up = st.file_uploader("或上传报告 (json / md / txt / csv / log)", type=["json", "md", "txt", "csv", "log"])
if up is not None and st.button("载入上传的文件（替换下面的数据）"):
    raw = up.getvalue()
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = raw.decode("gbk", errors="replace")
    set_data(text, f"来自上传文件 {up.name}")
if "adw_data" not in st.session_state:
    st.session_state["adw_data"] = store["data"]
st.text_area("发送给模型的数据（可直接粘贴或修改）", key="adw_data", height=300, on_change=data_edited)
if store["data"]:
    as_of = ad.data_as_of(store["data"])
    st.caption(f"{store['data_note'] or '手动输入'}｜" + (f"数据截止 {as_of}｜" if as_of else "")
               + f"{len(store['data']):,} 字符")
st.caption("以上内容会发送给所选的第三方模型服务商，请勿包含账户、持仓等敏感信息。")

# ───────────── ③ 模型 ─────────────
st.subheader("③ 参与的模型")
if store["picked"] is None:
    store["picked"] = [n for n in ad.PROVIDERS if ad.env_key(n)]
store["picked"] = [n for n in store["picked"] if n in ad.PROVIDERS]
picked = st.multiselect("至少选 2 个", list(ad.PROVIDERS), **keep(store, "picked", "adw_picked", []))
agents, missing = {}, []
for n in picked:
    a, b = st.columns(2)
    model = a.text_input(f"{n} 模型名", **keep(store["models"], n, f"adw_model_{n}", ad.PROVIDERS[n]["model"]))
    env = ad.PROVIDERS[n]["env"] + "_API_KEY"
    typed = b.text_input(f"{n} API key", type="password",
                         placeholder=f"已读取环境变量 {env}" if ad.env_key(n) else f"粘贴，或设置环境变量 {env}",
                         **keep(keys, n, f"adw_key_{n}", ""))
    key = typed.strip() or ad.env_key(n)
    if key and model.strip():
        agents[n] = (model.strip(), key)
    else:
        missing.append(n)

options = picked or ["—"]
if st.session_state.get("adw_moderator") not in options:
    st.session_state["adw_moderator"] = store["moderator"] if store["moderator"] in options else options[0]


def remember_moderator():
    store["moderator"] = st.session_state["adw_moderator"]
    ad.save_draft(store)


c1, c2 = st.columns(2)
moderator = c1.selectbox("汇总主持模型（只写归纳，结论方向由计票决定）", options, key="adw_moderator",
                         on_change=remember_moderator)
language = c2.radio("报告语言", ["中文", "English"], horizontal=True,
                    **keep(store, "language", "adw_language", "中文"))
if picked:
    st.caption(f"本轮约 {len(picked) * 2 + 1} 次模型调用，按各服务商计费。网页上粘贴的 key 只保存在内存里："
               "切换页面会保留，刷新网页或重启程序后需要重填。")
if missing:
    st.info("缺少 key 或模型名：" + "、".join(missing))


# ───────────── 开始 / 进度（后台运行）─────────────
def stage_of(job):
    s = job.session
    return job.session_id, bool(s), bool(s and s.get("tally"))


@st.fragment(run_every="2s")
def watch(session_id):
    job = ad.get_job(session_id)
    if job is None or job.done or stage_of(job) != st.session_state.get("ad_stage"):
        st.rerun()                      # 有新阶段内容或已经结束：整页刷新一次
    st.progress(job.fraction, text=job.text)
    st.caption("辩论在后台运行：可以切换到其它页面，回来后进度和结果都在。")


running = ad.running_job()
ready = len(agents) >= 2 and not missing and bool(store["data"].strip()) and running is None
if st.button("▶ 开始辩论（四大指数联合）", type="primary", disabled=not ready):
    try:
        new_job = ad.start_job(agents, store["template"], store["data"], ad.JOINT_TARGET, moderator, language)
    except Exception as e:  # noqa
        st.error(f"无法开始：{e}")
    else:
        store["view_id"] = new_job.session_id
        ad.save_draft(store)
        st.rerun()
if running:
    st.session_state["ad_stage"] = stage_of(running)
    watch(running.session_id)
viewed = ad.get_job(store["view_id"])
if viewed and viewed.done and viewed.error:
    st.error(f"运行失败：{viewed.error}")

# ───────────── ④ 结果与历史 ─────────────
st.subheader("④ 结论与记录")
ids = [p.stem for p in ad.list_sessions()]
if ids:
    if st.session_state.get("adw_history") not in ids:
        st.session_state["adw_history"] = store["view_id"] if store["view_id"] in ids else ids[0]
    selected = st.selectbox("历史记录", ids, key="adw_history")
    if st.button("打开所选记录"):
        store["view_id"] = selected
        ad.save_draft(store)
    st.download_button("下载全部结论 CSV（回测对照用）", ad.conclusions_csv().encode("utf-8-sig"),
                       "ai_debate_conclusions.csv", "text/csv")


def current_session():
    job = ad.get_job(store["view_id"])
    if job and job.session:
        return job.session
    path = ad.session_path(store["view_id"])
    try:
        return ad.load_session(path) if path and path.exists() else None
    except (OSError, ValueError):
        return None


def direction(verdict, horizon):
    return LABEL.get(((verdict or {}).get(horizon) or {}).get("direction"), "—")


def cell(t):
    """分指数表格里的一格：结论 + 票数 + 多数方平均自评信心。"""
    text = LABEL[t["result"]]
    if t["result"] in t["votes"]:
        conf = f"，信心 {t['confidence']}%" if t["confidence"] is not None else ""
        text += f"（{len(t['votes'][t['result']])}/{t['valid']} 票{conf}）"
    return text


s = current_session()
if not s:
    st.stop()

st.markdown(f"**{s['created']}　{s['target']}**　｜　数据截止 {s.get('data_as_of') or '—'}　｜　提示词版本 {s['template_version']}")
for stage, errs in s["errors"].items():
    for n, e in errs.items():
        st.error(f"{n} 在 {stage} 失败：{e}")

job = ad.get_job(s["id"])
if s["tally"]:
    st.markdown("**总体结论（四大指数整体）**")
    cols = st.columns(2)
    for col, h, title in zip(cols, ad.HORIZONS, ("短期 1–5 日", "中期 5–20 日")):
        t = s["tally"][h]
        col.metric(title, LABEL[t["result"]])
        votes = "；".join(f"{LABEL[d]} {len(v)}（{'、'.join(v)}）" for d, v in t["votes"].items() if v)
        conf = f"　多数方平均自评信心 {t['confidence']}%" if t["confidence"] is not None else ""
        col.caption(votes + conf)
        if t["abstained"]:
            col.caption("未给出合格结论：" + "、".join(t["abstained"]))
    if s.get("index_tally"):
        st.markdown("**分指数结论**")
        st.dataframe(pd.DataFrame([
            {"指数": nm, "短期 1–5 日": cell(t["short_term"]), "中期 5–20 日": cell(t["medium_term"])}
            for nm, t in s["index_tally"].items()]), hide_index=True, width="stretch")
    if s.get("carried_from_round1"):
        st.caption("沿用第一轮结论：" + "、".join(s["carried_from_round1"]))
elif job and not job.done:
    st.info("第一轮独立分析已返回，交叉辩论进行中…")
elif len(s["round1"]) < 2:
    st.error("成功返回的模型不足 2 个，无法辩论。")
else:
    st.warning("这场辩论没有跑完（程序中途停止或出错），只有部分内容。")

if s["round1"]:
    parsed = {r: {n: ad.parse_verdict(text, s.get("indices")) for n, text in s[r].items()}
              for r in ("round1", "round2")}
    st.markdown("**各模型的总体判断（初判 → 辩论后）**")
    st.dataframe(pd.DataFrame([
        {"模型": n,
         "短期·初判": direction(parsed["round1"].get(n), "short_term"),
         "短期·辩论后": direction(parsed["round2"].get(n), "short_term"),
         "中期·初判": direction(parsed["round1"].get(n), "medium_term"),
         "中期·辩论后": direction(parsed["round2"].get(n), "medium_term")}
        for n in s["round1"]]), hide_index=True, width="stretch")

tabs = st.tabs(["汇总：共识与分歧", "第一轮独立分析", "第二轮辩论", "输入数据"])
tabs[0].markdown(s["summary"] or "（未生成）")
for tab, key in ((tabs[1], "round1"), (tabs[2], "round2")):
    with tab:
        for n, text in s[key].items():
            with st.expander(n):
                st.markdown(text)
tabs[3].code(s["data"], language=None)
st.download_button("下载本次完整记录 (Markdown)", ad.to_markdown(s).encode("utf-8"), f"ai_debate_{s['id']}.md")
