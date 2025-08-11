
import os
import json
import math
import time
import requests
import pandas as pd
import numpy as np
import streamlit as st
import matplotlib.pyplot as plt
from datetime import datetime, timedelta, timezone

# --------------- CONFIG ---------------
APP_TITLE = "CapIntel — Live Signals (Polygon.io)"
DEFAULT_LOOKBACK_DAYS = 540  # ~18 months
HA_LONG_RUN_DAILY = 8
HA_LONG_RUN_WEEKLY = 4

# --------------- UI: SIDEBAR ---------------
st.set_page_config(page_title=APP_TITLE, page_icon="📈")
st.title("📈 CapIntel — Live Signals")
st.caption("Живые идеи в институциональном формате: entry/targets/stop + человеческие комментарии, без раскрытия методики.")

st.sidebar.header("Источник данных")
api_key_env = os.environ.get("POLYGON_API_KEY", "")
api_key = st.sidebar.text_input("Polygon API Key", value=api_key_env, type="password", help="Можешь также установить переменную окружения POLYGON_API_KEY")

asset_type = st.sidebar.selectbox("Тип актива", ["stocks/etf", "crypto", "forex"])
ticker_input = st.sidebar.text_input("Тикер", value="QQQ", help="Примеры: AAPL, QQQ, TSLA, BTCUSD, ETHUSD, EURUSD")

timeframe = st.sidebar.selectbox("Таймфрейм", ["Daily", "Weekly"])
lookback_days = st.sidebar.slider("История, дней", min_value=180, max_value=1200, value=DEFAULT_LOOKBACK_DAYS, step=30)

run_btn = st.sidebar.button("Загрузить и проанализировать")

# --------------- HELPERS ---------------
def map_polygon_ticker(asset_type: str, ticker: str) -> str:
    t = ticker.upper().strip()
    if asset_type == "crypto":
        # Polygon формат: X:BTCUSD
        if not t.startswith("X:"):
            t = "X:" + t
    elif asset_type == "forex":
        # Polygon формат: C:EURUSD
        if not t.startswith("C:"):
            t = "C:" + t
    else:
        # stocks/etf — как есть
        pass
    return t

def polygon_aggs(ticker: str, mult: int, timespan: str, date_from: str, date_to: str, api_key: str):
    url = f"https://api.polygon.io/v2/aggs/ticker/{ticker}/range/{mult}/{timespan}/{date_from}/{date_to}"
    params = {"adjusted": "true", "sort": "asc", "limit": 50000, "apiKey": api_key}
    r = requests.get(url, params=params, timeout=20)
    if r.status_code != 200:
        raise RuntimeError(f"Polygon error {r.status_code}: {r.text[:200]}")
    return r.json()

def to_df_aggs(json_data):
    results = json_data.get("results", [])
    if not results:
        return pd.DataFrame(columns=["ts","open","high","low","close","volume"])
    df = pd.DataFrame(results)
    df.rename(columns={"t":"ts","o":"open","h":"high","l":"low","c":"close","v":"volume"}, inplace=True)
    df["dt"] = pd.to_datetime(df["ts"], unit="ms", utc=True).dt.tz_convert("UTC")
    df = df[["dt","open","high","low","close","volume"]].set_index("dt").sort_index()
    return df

def resample_to_weekly(df_daily: pd.DataFrame) -> pd.DataFrame:
    # ISO week ends on Friday; we'll use 1W-FRI
    o = df_daily["open"].resample("1W-FRI").first()
    h = df_daily["high"].resample("1W-FRI").max()
    l = df_daily["low"].resample("1W-FRI").min()
    c = df_daily["close"].resample("1W-FRI").last()
    v = df_daily["volume"].resample("1W-FRI").sum()
    out = pd.concat([o,h,l,c,v], axis=1)
    out.columns = ["open","high","low","close","volume"]
    out.dropna(inplace=True)
    return out

def heiken_ashi(df: pd.DataFrame) -> pd.DataFrame:
    ha = df.copy()
    ha["ha_close"] = (ha["open"] + ha["high"] + ha["low"] + ha["close"]) / 4.0
    ha["ha_open"] = np.nan
    # initialize first ha_open
    if not ha.empty:
        ha.iloc[0, ha.columns.get_loc("ha_open")] = (ha["open"].iloc[0] + ha["close"].iloc[0]) / 2.0
        for i in range(1, len(ha)):
            prev = ha.iloc[i-1]
            ha.iloc[i, ha.columns.get_loc("ha_open")] = (prev["ha_open"] + prev["ha_close"]) / 2.0
    ha["ha_high"] = ha[["high","ha_open","ha_close"]].max(axis=1)
    ha["ha_low"] = ha[["low","ha_open","ha_close"]].min(axis=1)
    ha["ha_dir"] = np.where(ha["ha_close"] >= ha["ha_open"], 1, -1)  # 1=up, -1=down
    return ha

def count_last_run(series: pd.Series) -> int:
    if len(series) == 0:
        return 0
    last = series.iloc[-1]
    run = 0
    for val in series[::-1]:
        if val == last:
            run += 1
        else:
            break
    return run * (1 if last == 1 else -1)  # positive for up-run, negative for down-run

def fib_reference_levels(prev_high: float, prev_low: float, prev_close: float):
    # Internal reference levels (Fibonacci-based)
    rng = prev_high - prev_low
    mid = (prev_high + prev_low + prev_close) / 3.0
    upper1 = mid + 0.382 * rng
    upper2 = mid + 0.618 * rng
    upper3 = mid + 1.000 * rng
    lower1 = mid - 0.382 * rng
    lower2 = mid - 0.618 * rng
    lower3 = mid - 1.000 * rng
    return {
        "mid": mid,
        "upper": [upper1, upper2, upper3],
        "lower": [lower1, lower2, lower3]
    }

def nearest_level(price: float, levels: list):
    arr = np.array(levels, dtype=float)
    idx = np.abs(arr - price).argmin()
    return float(arr[idx]), int(idx)

def make_signal_pack(ticker: str, tf_name: str, df_ha: pd.DataFrame, refs: dict):
    # Current & previous context
    if len(df_ha) < 10:
        return None, "Недостаточно данных для анализа."
    cur_close = float(df_ha["close"].iloc[-1])
    cur_open = float(df_ha["open"].iloc[-1])
    last_dir = int(df_ha["ha_dir"].iloc[-1])
    run_len_signed = count_last_run(df_ha["ha_dir"])
    run_len = abs(run_len_signed)
    long_run_threshold = HA_LONG_RUN_WEEKLY if tf_name == "Weekly" else HA_LONG_RUN_DAILY

    # Determine zones (do not expose names in UI)
    upper_levels = refs["upper"]
    lower_levels = refs["lower"]
    mid_level = refs["mid"]

    # Closeness to nearest upper/lower
    up_near_val, up_idx = nearest_level(cur_close, upper_levels)
    low_near_val, low_idx = nearest_level(cur_close, lower_levels)

    # Decide regime
    near_upper = abs(cur_close - up_near_val) / cur_close <= 0.012  # within ~1.2%
    near_lower = abs(cur_close - low_near_val) / cur_close <= 0.012

    # Base scenarios per user's logic (translated to rules):
    # - Long one-sided move near upper zone -> expect correction to "key support" (use upper1->target lower/ mid blend)
    # - Long one-sided move near lower zone -> expect bounce to "key resistance"
    # - Otherwise WAIT mid-term, short-term opportunistic

    comments = []
    ideas = {}

    # Helper to build horizons
    def build_horizons(stance, entry_zone, targets, stop, short_cmt, mid_stance, mid_cmt, long_stance, long_entry, long_targets, long_stop, long_cmt):
        return {
            "short_term": {
                "timeframe": "1-5 days",
                "stance": stance,
                "entry_zone": entry_zone,
                "targets": targets,
                "stop": stop,
                "confidence": clip_conf(0.60 + (0.05 if near_upper or near_lower else 0.0) + (0.05 if run_len >= long_run_threshold else -0.05)),
                "comment": short_cmt
            },
            "mid_term": {
                "timeframe": "1-4 weeks",
                "stance": mid_stance,
                "entry_zone": None if mid_stance=="WAIT" else entry_zone,
                "targets": None if mid_stance=="WAIT" else targets,
                "stop": None if mid_stance=="WAIT" else stop,
                "confidence": clip_conf(0.55 + (0.05 if run_len >= long_run_threshold else -0.05)),
                "comment": mid_cmt
            },
            "long_term": {
                "timeframe": "1-6 months",
                "stance": long_stance,
                "entry_zone": long_entry,
                "targets": long_targets,
                "stop": long_stop,
                "confidence": clip_conf(0.70 + (0.05 if run_len >= long_run_threshold else 0.0)),
                "comment": long_cmt
            }
        }

    def clip_conf(x): return float(max(0.45, min(0.9, x)))

    # Default levels for entries/stops/targets
    def zone(a, b): return [round(min(a,b), 2), round(max(a,b), 2)]
    def round2(x): return float(np.round(x, 2))

    # Determine "key support/resistance" to speak about (without names)
    # If near upper -> key support is the first upper-level below current? Use upper_levels[0] as nearby, and target "towards mid"
    # We'll define key_support as: if near upper, target between (nearest upper and mid) and then mid/lower
    if near_upper and run_len_signed > 0 and run_len >= long_run_threshold:
        # bearish setup from top after long up-run
        entry = zone(cur_close*0.99, cur_close*1.005)
        t1 = round2((cur_close + mid_level) / 2.0)
        # Aim the "key support" as the closest strong support above lower_levels[0]; choose the highest of (mid, lower1)
        key_support = max(mid_level, lower_levels[0])
        t2 = round2(key_support)
        stop = round2(cur_close * 1.02)
        short_cmt = ("Цена у верхней границы, долго шла без передышки. "
                     "Ожидаю волну снижения к сильной поддержке, с промежуточной остановкой по пути.")
        mid_cmt = ("Если продавцы удержат контроль, движение продолжится в сторону ключевой зоны ниже. "
                   "Если рынок резко утащит вверх и закрепится, сценарий пересмотрю.")
        long_cmt = ("Базовый сценарий — постепенный откат к сильной поддержке. "
                    "В этой области буду смотреть реакцию и решать, переворачиваться ли в рост.")
        ideas = build_horizons(
            stance="SHORT",
            entry_zone=entry,
            targets=[t1, t2],
            stop=stop,
            short_cmt=short_cmt,
            mid_stance="WAIT",
            mid_cmt=mid_cmt,
            long_stance="SHORT",
            long_entry=entry,
            long_targets=[t2],
            long_stop=round2(cur_close * 1.03),
            long_cmt=long_cmt
        )
    elif near_lower and run_len_signed < 0 and run_len >= long_run_threshold:
        # bullish setup from bottom after long down-run
        entry = zone(cur_close*0.995, cur_close*1.01)
        t1 = round2((cur_close + mid_level) / 2.0)
        key_res = min(mid_level, upper_levels[0])
        t2 = round2(key_res)
        stop = round2(cur_close * 0.98)
        short_cmt = ("Цена у нижней границы, падение было затяжным. "
                     "Жду отскок к ближайшей сильной зоне выше.")
        mid_cmt = ("Если покупатели удержат инициативу, потенциал роста сохранится. "
                   "При слабой реакции вернусь к ожиданию.")
        long_cmt = ("Основной сценарий — движение к ключевому сопротивлению. "
                    "Там буду оценивать, есть ли силы на продолжение.")
        ideas = build_horizons(
            stance="BUY",
            entry_zone=entry,
            targets=[t1, t2],
            stop=stop,
            short_cmt=short_cmt,
            mid_stance="WAIT",
            mid_cmt=mid_cmt,
            long_stance="BUY",
            long_entry=entry,
            long_targets=[t2],
            long_stop=round2(cur_close * 0.97),
            long_cmt=long_cmt
        )
    else:
        # Neutral / indecisive -> WAIT mid-term, opportunistic short-term
        entry = zone(cur_close*0.995, cur_close*1.005)
        t1 = round2(cur_close * (1.01 if last_dir < 0 else 0.99))
        t2 = round2(cur_close * (1.02 if last_dir < 0 else 0.98))
        stop = round2(cur_close * (0.985 if last_dir < 0 else 1.015))
        stance = "BUY" if last_dir < 0 else "SHORT"
        short_cmt = ("Рынок в балансе, направленного преимущества нет. "
                     "Беру краткую идею от текущих уровней с контролем риска.")
        mid_cmt = ("Пока наблюдаю. Нужны признаки доминирования одной стороны у сильной зоны.")
        long_cmt = ("Долгосрочно жду подхода к ключевой области (поддержка/сопротивление) для набора позиции.")
        ideas = build_horizons(
            stance=stance,
            entry_zone=entry,
            targets=[t1, t2],
            stop=stop,
            short_cmt=short_cmt,
            mid_stance="WAIT",
            mid_cmt=mid_cmt,
            long_stance="WAIT",
            long_entry=None,
            long_targets=None,
            long_stop=None,
            long_cmt=long_cmt
        )

    out = {
        "id": int(time.time() % 10_000_000),
        "ticker": ticker,
        "timeframe": tf_name,
        "signal_datetime": datetime.utcnow().replace(tzinfo=timezone.utc).isoformat().replace("+00:00","Z"),
        **ideas,
        "next_check": (datetime.utcnow() + timedelta(days=7)).date().isoformat(),
        "cancel_conditions": [
            "Резкий импульс против идеи и закрепление выше/ниже ключевой зоны",
            "Новостной фактор с расширением спрэда"
        ]
    }
    return out, None

def plot_price(df: pd.DataFrame, title: str):
    fig, ax = plt.subplots()
    ax.plot(df.index, df["close"])
    ax.set_title(title)
    ax.set_xlabel("Date")
    ax.set_ylabel("Close")
    st.pyplot(fig)

# --------------- MAIN ---------------
if run_btn:
    if not api_key:
        st.error("Укажи Polygon API Key в сайдбаре.")
        st.stop()

    ticker_pol = map_polygon_ticker(asset_type, ticker_input)
    date_to = datetime.utcnow().date()
    date_from = (datetime.utcnow() - timedelta(days=int(lookback_days))).date()

    try:
        # Load daily as base
        data_json = polygon_aggs(ticker_pol, mult=1, timespan="day", date_from=str(date_from), date_to=str(date_to), api_key=api_key)
        df_daily = to_df_aggs(data_json)
        if df_daily.empty:
            st.error("Пустые данные. Проверь тикер/тип актива/ключ.")
            st.stop()

        if timeframe == "Weekly":
            df_tf = resample_to_weekly(df_daily)
            tf_name = "Weekly"
            long_run_thr = HA_LONG_RUN_WEEKLY
        else:
            df_tf = df_daily.copy()
            tf_name = "Daily"
            long_run_thr = HA_LONG_RUN_DAILY

        # Compute Heiken Ashi (internal)
        ha = heiken_ashi(df_tf)

        # Previous period for reference levels
        prev = ha.iloc[:-1].tail(1)
        if prev.empty:
            st.error("Недостаточно истории для расчёта уровней.")
            st.stop()
        prev_high = float(prev["high"].values[0])
        prev_low  = float(prev["low"].values[0])
        prev_close= float(prev["close"].values[0])
        refs = fib_reference_levels(prev_high, prev_low, prev_close)

        # Build signals
        pack, err = make_signal_pack(ticker_input.upper(), tf_name, ha, refs)
        if err:
            st.error(err)
            st.stop()

        # Output
        st.success("Данные загружены и проанализированы.")
        st.write(f"**{ticker_input.upper()} — {tf_name}** · Баров: {len(ha)} · Последняя цена: {ha['close'].iloc[-1]:.2f}")
        plot_price(ha.tail(180 if timeframe=='Daily' else 104), f"{ticker_input.upper()} ({tf_name}) — Close")

        # Human-readable
        st.markdown("---")
        st.subheader("📄 Human-readable")
        hr = pack
        st.write(f"📌 Идея №{hr['id']} — {hr['ticker']} ({hr['timeframe']})")
        st.caption(f"Сигнал от: {hr['signal_datetime']} · Следующая проверка: {hr['next_check']} · Отмена: {', '.join(hr['cancel_conditions'])}")

        for hz_key, hz_title in [("short_term","Краткосрок (1–5 дней)"),
                                 ("mid_term","Среднесрок (1–4 недели)"),
                                 ("long_term","Долгосрок (1–6 месяцев)")]:
            h = hr[hz_key]
            conf_pct = int(float(h.get("confidence",0))*100)
            with st.expander(f"{hz_title} · {h['stance']} · Уверенность: {conf_pct}%"):
                colA, colB = st.columns(2)
                with colA:
                    st.write(f"**Вход:** {h.get('entry_zone','—')}")
                    st.write(f"**Цели:** {h.get('targets','—')}")
                    st.write(f"**Стоп:** {h.get('stop','—')}")
                with colB:
                    st.write(f"**Комментарий:** {h.get('comment','')}")

        # JSON
        st.markdown("---")
        st.subheader("🗂 Machine-readable (JSON)")
        st.code(json.dumps(pack, ensure_ascii=False, indent=2), language="json")
        st.download_button("📥 Скачать сигнал (JSON)", data=json.dumps(pack, ensure_ascii=False, indent=2),
                           file_name=f"{ticker_input.upper()}_{tf_name}_signal.json", mime="application/json")

        st.info("Логика комментариев намеренно описательная: «верхняя/нижняя зона», «долгий односторонний ход». Методика внутри не раскрывается.")
    except Exception as e:
        st.error(f"Ошибка: {e}")
        st.stop()
else:
    st.info("Укажи API-ключ, тикер и нажми «Загрузить и проанализировать». Примеры тикеров: QQQ, AAPL, TSLA, BTCUSD, ETHUSD, EURUSD.")
