"""全局配置。板块成分、ETF 代码、阈值都在这里改，不需要动其它文件。"""
import os
from pathlib import Path

BASE = Path(__file__).resolve().parent
# 演示模式：只由 ASHARE_DEMO=1 明确开启。开启后一律读写 data_demo/（含 data_demo/daily），完全不碰真实日线目录；
# make_demo_data.py 也靠这一点保证不会把随机数写进真实数据（以前这里把真实目录写死，演示模式永远开不起来，
# 而 make_demo_data.py 会照写不误，会覆盖真实日线）。没开演示模式时行为和以前完全一样：日线目录固定为下面这一行。
# 注意：如果终端里残留 ASHARE_DEMO=1，页面会进入演示模式并显示红色提示条；用 Remove-Item Env:ASHARE_DEMO 关闭。
DEMO = os.environ.get("ASHARE_DEMO") == "1"
if not DEMO:
    os.environ["ASHARE_DAILY_DIR"] = r"E:\ashare_data\daily"
DATA_ROOT = BASE / ("data_demo" if DEMO else "data")
# 本地日线目录：把你下载好的指数/ETF/个股日线 csv 放这里（可有子目录），或用环境变量指定
DAILY_DIR = DATA_ROOT / "daily" if DEMO else Path(os.environ.get("ASHARE_DAILY_DIR", DATA_ROOT / "daily"))
#DAILY_DIR = Path(r"D:\ashare_data\daily")
# 自动下载缓存（融资融券 / 期指 / ETF 份额 / 下载的日线 / 更新日志…）放在「本地日线目录」下的 cache 子目录：
# 真实模式 E:\ashare_data\daily\cache，演示模式 data_demo/daily/cache。loaders 扫描日线时会跳过这个子目录。
# 旧版放在项目里的 data/cache（LEGACY_CACHE_DIR），下面的 migrate_legacy_cache() 第一次启动时把旧文件复制过来。
LEGACY_CACHE_DIR = BASE / "data" / "cache"
CACHE_DIR = DAILY_DIR / "cache"
for _p in (DAILY_DIR, CACHE_DIR):
    _p.mkdir(parents=True, exist_ok=True)


def migrate_legacy_cache(src=None, dst=None):
    """把旧位置（项目里的 data/cache）的缓存复制到新缓存目录，免得把几百天的数据重新下载一遍。
    只复制新位置还没有的文件：不覆盖、不移动、不删除旧文件（旧文件留着，确认没问题后自己删）。
    先写成 .copying 临时文件再改名，中途断掉不会留下半截文件；有文件复制失败时不做"已完成"标记，下次启动会再试。
    返回 dict(src, dst, copied, skipped, errors)；演示模式 / 没有可复制的旧文件 / 已经复制过 / 两个目录相同或互相包含 → 返回 None。
    环境变量 ASHARE_SKIP_CACHE_MIGRATION=1 可以跳过（测试用）。"""
    import json
    import shutil
    import time

    def say(msg):                               # 在 import 阶段运行：控制台编码再怪也不能让程序启动失败
        try:
            print(msg, flush=True)
        except Exception:  # noqa
            pass

    src = Path(src) if src is not None else LEGACY_CACHE_DIR
    dst = Path(dst) if dst is not None else CACHE_DIR
    if DEMO or os.environ.get("ASHARE_SKIP_CACHE_MIGRATION") == "1" or not src.is_dir():
        return None
    a, b = src.resolve(), dst.resolve()
    if a == b or a in b.parents or b in a.parents:
        return None
    marker = dst / ".legacy_cache_copied.json"
    if marker.exists():
        return None
    files = [p for p in src.rglob("*") if p.is_file()]
    todo = [p for p in files if not (dst / p.relative_to(src)).exists()]
    if not todo:                                # 没有旧文件，或新位置已经都有了：没什么可做，也不用提示
        if files:
            try:
                marker.write_text("{}", encoding="utf-8")
            except OSError:
                pass
        return None
    say(f"[config] 缓存目录已改为 {dst}；正在把旧缓存 {src} 里的 {len(todo)} 个文件复制过来"
        "（只复制缺的，旧文件不动，请稍等）…")
    copied, errors = 0, []
    for p in todo:
        q = dst / p.relative_to(src)
        tmp = q.with_name(q.name + ".copying")
        try:
            q.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, tmp)
            os.replace(tmp, q)
            copied += 1
        except Exception as e:  # noqa
            errors.append(f"{p.relative_to(src)}: {e}")
            try:
                tmp.unlink()
            except OSError:
                pass
    res = dict(src=str(src), dst=str(dst), copied=copied, skipped=len(files) - len(todo), errors=errors)
    if not errors:
        try:
            marker.write_text(json.dumps(dict(res, time=time.strftime("%Y-%m-%d %H:%M:%S")), ensure_ascii=False, indent=1),
                              encoding="utf-8")
        except OSError:
            pass
    say(f"[config] 旧缓存复制完成：{copied} 个，失败 {len(errors)} 个。")
    return res


CACHE_MIGRATION = migrate_legacy_cache()      # 结果给「数据」页提示用；没有动作时是 None

# 本地日线"成交额"列换算成"元"的乘数（本地是元就填 1，万元填 10000，千元填 1000）
AMOUNT_UNIT = float(os.environ.get("ASHARE_AMOUNT_UNIT", "1"))

# 四个宽基：指数代码、对应股指期货、合约乘数（元/点）
INDEXES = {
    "沪深300": dict(code="000300", fut="IF", mult=300),
    "上证50": dict(code="000016", fut="IH", mult=300),
    "中证500": dict(code="000905", fut="IC", mult=200),
    "中证1000": dict(code="000852", fut="IM", mult=200),
}
BENCH = "沪深300"

# 宽基 ETF（份额数据用交易所口径；深市 159xxx 的历史份额不易批量获取，先只放沪市，需要再加）
ETF_GROUPS = {
    "沪深300": ["510300", "510310", "510330"],
    "上证50": ["510050", "510100", "510710"],
    "中证500": ["510500", "512500", "510510"],
    "中证1000": ["512100", "560010"],
}

# 避险板块。代码凭记忆整理，首次使用请在侧边栏"代码核对"里确认本地都有数据，并自行校对龙头名单。
# role: defensive=纳入"防御综合"；cyclical=只做对照，不进综合；optional=默认不进综合
SECTORS = {
    "银行": dict(role="defensive", stocks=[
        ("601398", "工商银行"), ("601939", "建设银行"), ("601288", "农业银行"), ("601988", "中国银行"),
        ("601328", "交通银行"), ("601658", "邮储银行"), ("600036", "招商银行")]),
    "电力(水电/核电)": dict(role="defensive", stocks=[
        ("600900", "长江电力"), ("600025", "华能水电"), ("600886", "国投电力"),
        ("600674", "川投能源"), ("601985", "中国核电"), ("003816", "中国广核")]),
    "铁路公路": dict(role="defensive", stocks=[
        ("601006", "大秦铁路"), ("601816", "京沪高铁"), ("600350", "山东高速"), ("600377", "宁沪高速"),
        ("600548", "深高速"), ("600012", "皖通高速"), ("000429", "粤高速A"), ("601107", "四川成渝")]),
    "港口": dict(role="defensive", stocks=[
        ("600018", "上港集团"), ("001872", "招商港口"), ("601000", "唐山港"),
        ("601018", "宁波港"), ("601298", "青岛港")]),
    "煤炭": dict(role="defensive", stocks=[
        ("601088", "中国神华"), ("601225", "陕西煤业"), ("601898", "中煤能源")]),
    "石油石化": dict(role="defensive", stocks=[
        ("601857", "中国石油"), ("600028", "中国石化"), ("600938", "中国海油")]),
    "通信运营商": dict(role="defensive", stocks=[
        ("600941", "中国移动"), ("601728", "中国电信"), ("600050", "中国联通")]),
    "央企基建": dict(role="optional", stocks=[
        ("601390", "中国中铁"), ("601186", "中国铁建"), ("601668", "中国建筑"), ("601800", "中国交建")]),
    "消费防御": dict(role="optional", stocks=[
        ("600519", "贵州茅台"), ("600887", "伊利股份"), ("603288", "海天味业")]),
    "黄金": dict(role="optional", stocks=[
        ("601899", "紫金矿业"), ("600547", "山东黄金"), ("600489", "中金黄金")]),
    "航运(周期对照)": dict(role="cyclical", stocks=[
        ("601919", "中远海控"), ("601872", "招商轮船"), ("600026", "中远海能")]),
}
# 参考 ETF（本地有日线就显示）
REF_ETFS = {"红利ETF": "510880", "红利低波ETF": "512890", "黄金ETF": "518880", "国债ETF": "511010"}

# 前20会员里重点看的席位
WATCH_MEMBERS = ["中信期货", "国泰君安", "海通期货", "华泰期货", "东证期货", "银河期货", "中信建投", "广发期货"]

# "空单性质"判断阈值（金额单位：亿元）。这些数是启发式的，需要用回测页检验后再调。
HEDGE = dict(window=5, min_short_add=5.0, ratio_lo=0.5, ratio_hi=1.5, ratio_spec=2.0)

# 自动下载的起始日期（日线、外资代理）；首次回补从这里开始
PX_START = "20190101"
# 外资代理指标：A50 在新浪外盘期货里的代码，若接口改名可在此调整
A50_SYMBOL = "CHA50CFD"   # 实测：新浪 XIN9 不可用，CHA50CFD 可用

# 数据源：auto=有 Tushare token 就优先用它、失败再用免费源；free=只用免费源；tushare=只用 Tushare
SOURCE = os.environ.get("ASHARE_SOURCE", "auto")
# Tushare 每分钟最多调用次数（你的账号 daily 接口上限是 50 次/分，留余量用 42）
TUSHARE_CALLS_PER_MIN = int(os.environ.get("TUSHARE_CALLS_PER_MIN", "42"))
# token 优先读环境变量 TUSHARE_TOKEN，其次读日线目录里的 token 文件（E:\ashare_data\daily\token，里面只放 token 一行；
# 也认同目录下的 token.txt，或 token 文件夹里的 .txt）；都没有时才读旧位置：项目目录里的 tushare_token.txt。
# 这些文件都不在 GitHub 仓库里（旧位置的 tushare_token.txt 已在 .gitignore）。
TOKEN_FILE = DAILY_DIR / "token"
LEGACY_TOKEN_FILE = BASE / "tushare_token.txt"

# 自动更新：收盘后（默认 17:30 后）在交易日首次打开网页、或由计划任务调用 auto_update.py 时，自动补齐最新数据。
# 环境变量 ASHARE_AUTO_UPDATE=0 可整体关闭默认值（网页「数据」页里的开关优先）。
AUTO_UPDATE_DEFAULT = os.environ.get("ASHARE_AUTO_UPDATE", "1") != "0"
READY_CUTOFF = "17:30"

# ⑦ 汇率因子（美元兑人民币）。eps：MA20 近5个交易日的变化超过它(0.001 = 0.1%)且 MA5 与 MA20 同向才记 ±1，否则记 0；
# max_stale_days：超过这么多天没有新汇率数据时记为缺失。
FX_FACTOR = dict(eps=0.001, max_stale_days=10)

# ───────── 加权评分（指数分析页「🧮 加权评分」、score_report.py）─────────
# 每个因子：水平分 = 当前值在过去 window 个交易日里的百分位（映射到 -1~+1）；
#           动量分 = 近期变化幅度（5/10 日或 10/30 日）的百分位（-1~+1）；
#           因子分 = 水平占比 × 水平分 + (1-水平占比) × 动量分。
# 综合分 = Σ 权重 × 因子分 × 100（-100~+100），再做 3 日指数平滑；偏多/偏空要连续 3 天超过 ±25 才确认。
# 权重是判断，不是拟合结果（样本太短，回测定不出权重）；改完权重后用 python score_report.py 重新检验。
SCORE = dict(
    window=250,            # 百分位窗口（交易日）
    min_periods=120,       # 窗口内至少有这么多有效值才给分位；不足 window 时页面标「短历史」
    smooth=3,              # 先对每个原始指标做 N 日均值，减少单日噪声
    mom_blend=(0.6, 0.4),  # 动量分 = 0.6 × 短窗口变化的分位 + 0.4 × 长窗口变化的分位
    horizons={
        "short": dict(label="短期（5–10 个交易日）", mom_windows=(5, 10)),
        "mid": dict(label="中期（10–30 个交易日）", mom_windows=(10, 30)),
    },
    weights={              # f1=①避险板块 f2=②ETF资金 f3=③期指持仓 f4=④融资融券 f5=⑤均线 f6=⑥跨境资金 f7=⑦汇率；各期之和=1
        "short": dict(f1=0.12, f2=0.18, f3=0.20, f4=0.17, f5=0.18, f6=0.09, f7=0.06),
        "mid": dict(f1=0.15, f2=0.14, f3=0.12, f4=0.19, f5=0.22, f6=0.11, f7=0.07),
    },
    level_share=dict(f1=0.50, f2=0.40, f3=0.30, f4=0.40, f5=0.50, f6=0.35, f7=0.25),   # 因子分里"水平"的占比，其余是动量
    crowd_start=0.80,      # ①④ 的拥挤度规则：水平分位超过 80% 后，水平分从 +0.6 逐步滑到 crowd_floor（极端拥挤时不再加分）
    crowd_floor=-0.60,
    etf_extreme=0.03,      # ②：5 日净申购/规模 ≥ 3% 视为政策资金（护盘）事件，该日 ② 记 0，页面标注
    etf_extreme_hold=20,   # ②：事件资金会留在 20 日净申购里，所以标记从最后一次极端读数起再延续这么多个交易日（1 = 只标 5 日窗口）
    equalize=True,         # 各因子分按自身过去 window 日的波动幅度归一（只用当时已知数据），避免个别因子实际权重偏离名义权重
    ema_span=3,            # 综合分的指数平滑跨度
    enter=25, exit=10, confirm_days=3,     # 偏多：连续 3 天 > +25 才确认，回落到 +10 以下才解除；偏空对称
    min_weight_share=0.70,                 # 当日有数据的因子权重占比低于 70% 时不给结论（数据不足）
    sens_sets=200, sens_bounds=(0.05, 0.30),   # 权重敏感度：随机抽 200 组权重（每个 5%~30%），看结论是否与默认权重一致
    deep_backfill_days=750,                # 「数据」页「评分用深度回补」的默认交易日数
)
