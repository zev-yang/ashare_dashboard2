"""页面：多 AI 辩论。提示词面板 → 数据 → 独立分析 → 交叉辩论 → 计票结论。"""
import pandas as pd
import streamlit as st

import ai_debate as ad
import ai_snapshot
import config

st.title("🤝 多 AI 辩论分析")
st.warning(ad.RISK_STATEMENT)

# ───────────── ① 提示词面板 ─────────────
st.subheader("① 提示词框架 (Prompt panel)")
st.session_state.setdefault("ad_template", ad.load_template())
with st.expander("编辑固定分析框架 / 辩论规则"):
    st.text_area("每次分析都会自动附加", key="ad_template", height=420)
    a, b = st.columns(2)
    if a.button("💾 保存模板"):
        ad.save_template(st.session_state["ad_template"])
        st.success("已保存")
    b.button("恢复默认（不覆盖已保存文件）", on_click=lambda: st.session_state.update(ad_template=ad.DEFAULT_TEMPLATE))
    st.caption(f"当前版本号 {ad.template_version(st.session_state['ad_template'])}。风险声明和结论格式由程序固定追加。")

# ───────────── ② 数据 ─────────────
st.subheader("② 量化数据")
st.session_state.setdefault("ad_data", "")
c1, c2 = st.columns([2, 1])
target = c1.selectbox("分析对象", list(config.INDEXES), key="ad_target")


def _sync():
    try:
        st.session_state["ad_data"] = ai_snapshot.build(st.session_state["ad_target"])
        st.session_state.pop("ad_sync_error", None)
    except Exception as e:  # noqa
        st.session_state["ad_sync_error"] = str(e)


c2.button("📥 从本看板同步最新因子", on_click=_sync, width="stretch")
if st.session_state.get("ad_sync_error"):
    st.error(f"同步失败：{st.session_state['ad_sync_error']}")
up = st.file_uploader("或上传报告 (json / md / txt / csv / log)", type=["json", "md", "txt", "csv", "log"])
if up is not None and st.button("载入上传的文件"):
    raw = up.getvalue()
    try:
        st.session_state["ad_data"] = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        st.session_state["ad_data"] = raw.decode("gbk", errors="replace")
st.text_area("发送给模型的数据（可直接粘贴或修改）", key="ad_data", height=260)
st.caption("切换分析对象后请重新同步。以上内容会发送给所选的第三方模型服务商，请勿包含账户、持仓等敏感信息。")

# ───────────── ③ 模型 ─────────────
st.subheader("③ 参与的模型")
picked = st.multiselect("至少选 2 个", list(ad.PROVIDERS), default=[n for n in ad.PROVIDERS if ad.env_key(n)])
agents, missing = {}, []
for n in picked:
    a, b = st.columns(2)
    model = a.text_input(f"{n} 模型名", ad.PROVIDERS[n]["model"], key=f"ad_model_{n}")
    env = ad.PROVIDERS[n]["env"] + "_API_KEY"
    typed = b.text_input(f"{n} API key", type="password", key=f"ad_key_{n}",
                         placeholder=f"已读取环境变量 {env}" if ad.env_key(n) else f"粘贴，或设置环境变量 {env}")
    key = typed.strip() or ad.env_key(n)
    if key and model.strip():
        agents[n] = (model.strip(), key)
    else:
        missing.append(n)
c1, c2 = st.columns(2)
moderator = c1.selectbox("汇总主持模型（只写归纳，结论方向由计票决定）", picked or ["—"])
language = c2.radio("报告语言", ["中文", "English"], horizontal=True)
if picked:
    st.caption(f"本轮约 {len(picked) * 2 + 1} 次模型调用，按各服务商计费。网页上粘贴的 key 只保留在本次会话。")
if missing:
    st.info("缺少 key 或模型名：" + "、".join(missing))

ready = len(agents) >= 2 and not missing and st.session_state["ad_data"].strip()
if st.button("▶ 开始辩论", type="primary", disabled=not ready):
    bar = st.progress(0.0, text="① 独立分析进行中（可能需要几分钟，请勿切换页面或点击其它按钮）")
    try:
        s = ad.run_debate(agents, st.session_state["ad_template"], st.session_state["ad_data"], target,
                          moderator, language,
                          progress=lambda f, t: bar.progress(min(float(f), 1.0), text=t))
        st.session_state["ad_session"] = s
    except Exception as e:  # noqa
        st.error(f"运行失败：{e}")
    bar.empty()

# ───────────── ④ 结果与历史 ─────────────
st.subheader("④ 结论与记录")
history = ad.list_sessions()
if history:
    sel = st.selectbox("历史记录", history, format_func=lambda p: p.stem)
    if st.button("打开所选记录"):
        st.session_state["ad_session"] = ad.load_session(sel)
    st.download_button("下载全部结论 CSV（回测对照用）", ad.conclusions_csv().encode("utf-8-sig"),
                       "ai_debate_conclusions.csv", "text/csv")

s = st.session_state.get("ad_session")
if not s:
    st.stop()

st.markdown(f"**{s['created']}　{s['target']}**　｜　提示词版本 {s['template_version']}")
for stage, errs in s["errors"].items():
    for n, e in errs.items():
        st.error(f"{n} 在 {stage} 失败：{e}")

LABEL = {"bullish": "🔴 看多", "bearish": "🟢 看空", "neutral": "⚪ 中性",
         "no_consensus": "🟡 无多数结论", "insufficient": "有效票不足"}
if s["tally"]:
    cols = st.columns(2)
    for col, h, title in zip(cols, ad.HORIZONS, ("短期 1–5 日", "中期 5–20 日")):
        t = s["tally"][h]
        col.metric(title, LABEL[t["result"]])
        votes = "；".join(f"{LABEL[d]} {len(v)}（{'、'.join(v)}）" for d, v in t["votes"].items() if v)
        conf = f"　多数方平均自评信心 {t['confidence']}%" if t["confidence"] is not None else ""
        col.caption(votes + conf)
        if t["abstained"]:
            col.caption("未给出合格结论：" + "、".join(t["abstained"]))
    if s.get("carried_from_round1"):
        st.caption("沿用第一轮结论：" + "、".join(s["carried_from_round1"]))
    st.dataframe(pd.DataFrame([
        {"模型": n, **{f"{'短期' if h == 'short_term' else '中期'}{k}": (
            (ad.parse_verdict(s[r].get(n, "")) or {}).get(h, {}).get("direction", "—"))
            for h in ad.HORIZONS for r, k in (("round1", "·初判"), ("round2", "·辩论后"))}}
        for n in s["round1"]]), hide_index=True, width="stretch")
else:
    st.error("成功返回的模型不足 2 个，无法辩论。")

tabs = st.tabs(["汇总：共识与分歧", "第一轮独立分析", "第二轮辩论", "输入数据"])
tabs[0].markdown(s["summary"] or "（未生成）")
for tab, key in ((tabs[1], "round1"), (tabs[2], "round2")):
    with tab:
        for n, text in s[key].items():
            with st.expander(n):
                st.markdown(text)
tabs[3].code(s["data"], language=None)
st.download_button("下载本次完整记录 (Markdown)", ad.to_markdown(s).encode("utf-8"), f"ai_debate_{s['id']}.md")
