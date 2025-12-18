import os
import json
import logging
import asyncio
from dataclasses import dataclass
from typing import List, Dict, Any
import io
from threading import Lock

import numpy as np
import pandas as pd
import ccxt

import matplotlib
matplotlib.use("Agg", force=True)
import matplotlib.pyplot as plt

from telegram import (
    Update,
    InlineKeyboardButton,
    InlineKeyboardMarkup,
    ReplyKeyboardMarkup,
)
from telegram.constants import ParseMode
from telegram.ext import (
    Application,
    CommandHandler,
    ContextTypes,
    CallbackQueryHandler,
    MessageHandler,
    filters,
)
import pytz
from datetime import datetime, timedelta

MSK_TZ = pytz.timezone("Europe/Moscow")

LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO").upper()
logging.basicConfig(
    level=getattr(logging, LOG_LEVEL, logging.INFO),
    format="%(asctime)s | %(levelname)-7s | %(message)s",
    datefmt="%H:%M:%S",
)
LOG = logging.getLogger("trendline-bot")

TG_TOKEN = os.getenv("TG_TOKEN", "")
PROXY_HOST = os.getenv("PROXY_HOST", "")
PROXY_PORT = os.getenv("PROXY_PORT", "")
PROXY_USER = os.getenv("PROXY_USER", "")
PROXY_PASS = os.getenv("PROXY_PASS", "")

if PROXY_HOST and PROXY_PORT:
    if PROXY_USER and PROXY_PASS:
        PROXY_URL = f"http://{PROXY_USER}:{PROXY_PASS}@{PROXY_HOST}:{PROXY_PORT}"
    else:
        PROXY_URL = f"http://{PROXY_HOST}:{PROXY_PORT}"
else:
    PROXY_URL = None

BYBIT = ccxt.bybit(
    {
        "enableRateLimit": True,
        "timeout": 15000,
    }
)
BYBIT.options.setdefault("defaultType", "swap")
BYBIT.options.setdefault("adjustForTimeDifference", True)

BINANCE = ccxt.binance(
    {
        "enableRateLimit": True,
        "timeout": 15000,
        "options": {
            "defaultType": "future",
            "defaultMarket": "future",
            "adjustForTimeDifference": True,
        },
        "headers": {
            "User-Agent": "Mozilla/5.0",
        },
    }
)

SWING_WIDTH = 3
SWING_DEPTH_PCT = 0.002

MIN_BARS_BETWEEN_SWINGS = 8
MAX_LINE_AGE = 150

MIN_REL_MOVE = 0.0015
MAX_REL_MOVE = 0.5

TOUCH_TOL_PCT = 0.006
BREAK_TOL_PCT = TOUCH_TOL_PCT

SLOPE_TOL = 1e-5
INTERCEPT_TOL = 0.01

BREAK_VOL_WINDOW = 30
BREAK_VOL_MULT = 1.2

MIN_DAILY_USD = 20_000_000
SCAN_LIMIT = 200

ASYNC_CONCURRENCY = 6
SEM = asyncio.Semaphore(ASYNC_CONCURRENCY)

PREVIOUS_SCAN_SYMBOLS: set[str] = set()
PREVIOUS_SEEN_SIGNALS: Dict[str, set[tuple]] = {}

BTC_CORR_THRESHOLD = 0.5
BTC_CORR_WINDOW_BARS = 96

AUTO_WINDOW_HOURS = 1
AUTO_SEEN_KEYS: set[tuple] = set()

AUTOSCAN_STATE_FILE = "autoscan_state.json"

_PLOT_LOCK = Lock()


def seconds_until_next_hour() -> int:
    now = datetime.utcnow()
    next_hour = (now.replace(minute=0, second=0, microsecond=0) + timedelta(hours=1))
    delta = (next_hour - now).total_seconds()
    return max(1, int(delta))


def seconds_until_next_5m() -> int:
    now = datetime.utcnow()
    minute = now.minute

    next_block_minute = (minute // 5 + 1) * 5
    if next_block_minute >= 60:
        next_time = now.replace(minute=0, second=0, microsecond=0) + timedelta(hours=1)
    else:
        next_time = now.replace(minute=next_block_minute, second=0, microsecond=0)

    delta = (next_time - now).total_seconds()
    return max(1, int(delta))


def to_msk(ts: pd.Timestamp) -> pd.Timestamp:
    return ts.tz_convert(MSK_TZ)


def html_escape(s: str) -> str:
    return (
        s.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
    )


def normalize_symbol(raw: str) -> str:
    s = raw.strip().upper()
    if "/" in s:
        return s
    if s.endswith("USDT"):
        base = s[:-4]
        return f"{base}/USDT:USDT"
    return s


def ccxt_symbol_to_ticker(sym: str) -> str:
    s = sym
    if ":" in s:
        s = s.split(":")[0]
    return s.replace("/", "")


def exchange_label(exch_id: str) -> str:
    if exch_id == "bybit":
        return "Bybit"
    if exch_id == "binance":
        return "Binance"
    return exch_id


def get_btc_symbol_for_exchange(exch_id: str) -> str:
    exch_id = exch_id.lower()
    if exch_id == "bybit":
        return "BTC/USDT:USDT"
    if exch_id == "binance":
        return "BTC/USDT"
    return "BTC/USDT"


def exchange_tv_prefix(exch_id: str) -> str:
    if exch_id == "bybit":
        return "BYBIT"
    if exch_id == "binance":
        return "BINANCE"
    return exch_id.upper()


def fetch_ohlc(
    exchange: ccxt.Exchange,
    symbol: str,
    timeframe: str = "15m",
    limit: int = 500,
) -> pd.DataFrame:
    try:
        ohlc = exchange.fetch_ohlcv(symbol, timeframe=timeframe, limit=limit)
    except Exception as e:
        LOG.warning(f"fetch_ohlc error {exchange.id} {symbol} [{timeframe}]: {e}")
        return pd.DataFrame()

    df = pd.DataFrame(
        ohlc,
        columns=["time", "open", "high", "low", "close", "volume"],
    )
    df["time"] = pd.to_datetime(df["time"], unit="ms", utc=True)
    df.set_index("time", inplace=True)
    return df


def compute_btc_correlation(
    exch_id: str,
    exchange: ccxt.Exchange,
    df_symbol: pd.DataFrame,
    timeframe: str = "15m",
    window_bars: int = BTC_CORR_WINDOW_BARS,
) -> float | None:
    try:
        btc_symbol = get_btc_symbol_for_exchange(exch_id)
        df_btc = fetch_ohlc(exchange, btc_symbol, timeframe=timeframe, limit=len(df_symbol))
        if df_btc.empty:
            return None

        df_sym = df_symbol.copy()
        common_index = df_sym.index.intersection(df_btc.index)
        if len(common_index) < window_bars // 2:
            return None

        df_sym = df_sym.loc[common_index].tail(window_bars)
        df_btc = df_btc.loc[common_index].tail(window_bars)

        if len(df_sym) < 10:
            return None

        r_sym = df_sym["close"].pct_change()
        r_btc = df_btc["close"].pct_change()

        mask = r_sym.notna() & r_btc.notna()
        r_sym = r_sym[mask]
        r_btc = r_btc[mask]

        if len(r_sym) < 10:
            return None

        corr = float(r_sym.corr(r_btc))
        return corr
    except Exception as e:
        LOG.warning(f"compute_btc_correlation error {exch_id}: {e}")
        return None


def get_top_usdt_swaps_by_volume(
    exchange: ccxt.Exchange,
    limit: int = SCAN_LIMIT,
    min_daily_usd: float = MIN_DAILY_USD,
) -> list[str]:
    syms: list[tuple[str, float]] = []

    try:
        markets = exchange.load_markets()
        tickers = exchange.fetch_tickers()

        for sym, m in markets.items():
            if not m.get("swap"):
                continue
            if m.get("quote") != "USDT":
                continue
            if not m.get("active", True):
                continue

            if exchange.id == "binance":
                ct = m.get("info", {}).get("contractType", "")
                if ct not in ("PERPETUAL", "LinearPerpetual"):
                    continue

            t = tickers.get(sym, {})
            qv = None

            if "quoteVolume" in t and t["quoteVolume"] is not None:
                try:
                    qv = float(t["quoteVolume"])
                except Exception:
                    qv = None

            if qv is None:
                info = t.get("info") or {}
                for k in (
                    "turnover24h",
                    "turnover24hUsd",
                    "volumeUsd24h",
                    "quoteVolume",
                    "volume",
                    "baseVolume",
                ):
                    if k in info and info[k] not in (None, "NULL"):
                        try:
                            qv = float(info[k])
                            break
                        except Exception:
                            pass

            if qv is None:
                qv = 0.0

            if qv < min_daily_usd:
                continue

            syms.append((sym, qv))

        syms.sort(key=lambda x: x[1], reverse=True)
        picked = [s for s, _ in syms[:limit]]

        LOG.info(
            f"[{exchange.id}] Selected {len(picked)} USDT swap markets (>= {min_daily_usd:,} USD)"
        )
        return picked

    except Exception as e:
        LOG.warning(f"get_top_usdt_swaps_by_volume error {exchange.id}: {e}")
        return []


def linkify_symbol(symbol_ccxt: str, exch_id: str) -> str:
    ticker = ccxt_symbol_to_ticker(symbol_ccxt)
    tv_prefix = exchange_tv_prefix(exch_id)
    tv_url = f"https://www.tradingview.com/chart/?symbol={tv_prefix}:{ticker}.P"
    tv = f"<a href=\"{html_escape(tv_url)}\">TV</a>"
    return f"<b>{html_escape(ticker)}</b> ({tv})"


def chunk_text(text: str, limit: int = 3800) -> list[str]:
    parts: list[str] = []
    cur = ""
    for line in text.splitlines(keepends=True):
        if len(cur) + len(line) > limit:
            parts.append(cur)
            cur = line
        else:
            cur += line
    if cur:
        parts.append(cur)
    return parts


def find_swings(
    df: pd.DataFrame,
    width: int = SWING_WIDTH,
    depth_pct: float = SWING_DEPTH_PCT,
) -> tuple[List[int], List[int]]:
    lows: List[int] = []
    highs: List[int] = []

    for i in range(width, len(df) - width):
        window = df.iloc[i - width : i + width + 1]
        idx_center = df.index[i]

        low_val = df["low"].iloc[i]
        high_val = df["high"].iloc[i]

        window_lows = window["low"]
        window_highs = window["high"]

        other_lows = window_lows[window_lows.index != idx_center]
        other_highs = window_highs[window_highs.index != idx_center]

        other_min_low = other_lows.min()
        other_max_high = other_highs.max()

        is_local_min = (
            low_val == window_lows.min()
            and (window_lows == low_val).sum() == 1
        )
        is_deep_enough_low = (
            low_val <= other_min_low * (1 - depth_pct)
        ) if np.isfinite(other_min_low) else False

        if is_local_min and is_deep_enough_low:
            lows.append(i)

        is_local_max = (
            high_val == window_highs.max()
            and (window_highs == high_val).sum() == 1
        )
        is_tall_enough_high = (
            high_val >= other_max_high * (1 + depth_pct)
        ) if np.isfinite(other_max_high) else False

        if is_local_max and is_tall_enough_high:
            highs.append(i)

    return lows, highs


@dataclass
class Trendline:
    direction: str
    slope: float
    intercept: float
    anchor_indices: list
    touch_indices: list
    created_at: int


@dataclass
class BreakoutSignal:
    line: Trendline
    break_index: int
    side: str


def line_from_points(t1, y1, t2, y2):
    x1 = t1.timestamp()
    x2 = t2.timestamp()

    if x2 == x1:
        return None, None

    slope = (y2 - y1) / (x2 - x1)
    intercept = y1 - slope * x1
    return slope, intercept


def price_on_line(slope, intercept, ts):
    return slope * ts.timestamp() + intercept


def is_similar_line(line1: Trendline, line2: Trendline) -> bool:
    if line1.direction != line2.direction:
        return False
    if abs(line1.slope - line2.slope) > SLOPE_TOL:
        return False
    if abs(line1.intercept - line2.intercept) > INTERCEPT_TOL:
        return False
    return True


def is_touch_on_correct_side(direction, pk, line_price, tol_pct) -> bool:
    rel_diff = (pk - line_price) / pk

    if direction == "up":
        return 0 <= rel_diff <= tol_pct
    else:
        return -tol_pct <= rel_diff <= 0


def detect_trendlines(df: pd.DataFrame) -> List[Trendline]:
    swing_lows, swing_highs = find_swings(df, SWING_WIDTH, SWING_DEPTH_PCT)

    lines_low = _detect_trendlines_one_side(
        df=df,
        swing_indices=swing_lows,
        price_series=df["low"],
        direction="up",
    )

    lines_high = _detect_trendlines_one_side(
        df=df,
        swing_indices=swing_highs,
        price_series=df["high"],
        direction="down",
    )

    lines = lines_low + lines_high

    unique: List[Trendline] = []
    for l in lines:
        if not any(is_similar_line(l, u) for u in unique):
            unique.append(l)

    return unique


def _detect_trendlines_one_side(
    df: pd.DataFrame,
    swing_indices: List[int],
    price_series: pd.Series,
    direction: str,
) -> List[Trendline]:
    results: List[Trendline] = []
    times = df.index

    for idx_i in range(len(swing_indices)):
        i = swing_indices[idx_i]
        ti = times[i]
        pi = price_series.iloc[i]

        for idx_j in range(idx_i + 1, len(swing_indices)):
            j = swing_indices[idx_j]

            if j - i < MIN_BARS_BETWEEN_SWINGS:
                continue
            if j - i > MAX_LINE_AGE:
                break

            tj = times[j]
            pj = price_series.iloc[j]

            rel_move = abs(pj - pi) / pi
            if not (MIN_REL_MOVE <= rel_move <= MAX_REL_MOVE):
                continue

            slope, intercept = line_from_points(ti, pi, tj, pj)
            if slope is None:
                continue

            if direction == "up" and slope <= 0:
                continue
            if direction == "down" and slope >= 0:
                continue

            touch_idxs = [i, j]
            broken = False

            for k in swing_indices:
                if k <= i or k == j:
                    continue

                tk = times[k]
                pk = price_series.iloc[k]
                line_price = price_on_line(slope, intercept, tk)

                rel_diff = (pk - line_price) / pk

                if direction == "up" and rel_diff < -BREAK_TOL_PCT:
                    broken = True
                    break
                if direction == "down" and rel_diff > BREAK_TOL_PCT:
                    broken = True
                    break

                if is_touch_on_correct_side(direction, pk, line_price, TOUCH_TOL_PCT):
                    touch_idxs.append(k)

            if broken:
                continue

            touch_idxs = sorted(set(touch_idxs))
            if len(touch_idxs) < 3:
                continue

            created_at = touch_idxs[2]
            results.append(
                Trendline(
                    direction=direction,
                    slope=slope,
                    intercept=intercept,
                    anchor_indices=[i, j],
                    touch_indices=touch_idxs,
                    created_at=created_at,
                )
            )

    return results


def find_breakouts(
    df: pd.DataFrame,
    lines: List[Trendline],
    use_volume_filter: bool = True,
    vol_window: int = BREAK_VOL_WINDOW,
    vol_mult: float = BREAK_VOL_MULT,
    vol_col: str = "volume",
) -> List[BreakoutSignal]:
    signals: List[BreakoutSignal] = []

    if use_volume_filter and vol_col in df.columns:
        vol_ma = df[vol_col].rolling(vol_window).mean()
    else:
        vol_ma = None
        use_volume_filter = False

    for line in lines:
        start = line.created_at + 1
        if start >= len(df):
            continue

        for k in range(start, len(df)):
            close_k = df["close"].iloc[k]
            line_price = price_on_line(line.slope, line.intercept, df.index[k])
            prev_close = df["close"].iloc[k - 1] if k > 0 else close_k

            breakout = False
            side = None

            if line.direction == "up":
                if prev_close >= line_price and close_k < line_price:
                    breakout = True
                    side = "short"
            else:
                if prev_close <= line_price and close_k > line_price:
                    breakout = True
                    side = "long"

            if not breakout:
                continue

            if use_volume_filter:
                if k < vol_window:
                    continue
                avg_vol = vol_ma.iloc[k]
                vol_k = df[vol_col].iloc[k]
                if np.isnan(avg_vol) or vol_k < vol_mult * avg_vol:
                    continue

            signals.append(
                BreakoutSignal(
                    line=line,
                    break_index=k,
                    side=side,
                )
            )
            break

    return signals


def format_signal_line(df: pd.DataFrame, s: BreakoutSignal) -> str:
    t = df.index[s.break_index]
    price = df["close"].iloc[s.break_index]
    vol = df["volume"].iloc[s.break_index] if "volume" in df.columns else float("nan")

    side_emoji = "🟢" if s.side == "long" else "🔴"
    arrow_emoji = "⬆️" if s.side == "long" else "⬇️"
    line_txt = "along an uptrend line" if s.line.direction == "up" else "along a downtrend line"

    return (
        f"{side_emoji} {s.side.upper()} {arrow_emoji} | "
        f"{to_msk(t):%d.%m %H:%M} | price={price:.4f} | "
        f"vol={int(vol) if np.isfinite(vol) else '—'} | "
        f"touches={len(s.line.touch_indices)} | {line_txt}"
    )


def render_chart(
    df: pd.DataFrame,
    lines: List[Trendline],
    signals: List[BreakoutSignal],
    bars: int = 300,
) -> io.BytesIO:
    buf = io.BytesIO()
    if df.empty:
        return buf

    main_line: Trendline | None = None
    main_break_idx: int | None = None

    if signals:
        main_sig = max(signals, key=lambda s: s.break_index)
        main_line = main_sig.line
        main_break_idx = main_sig.break_index
    elif lines:
        main_line = max(lines, key=lambda l: max(l.touch_indices))

    if main_line is None:
        sub = df.tail(bars)
        with _PLOT_LOCK:
            fig, ax = plt.subplots(figsize=(10, 6))
            for t, row in sub.iterrows():
                o, h, l, c = row["open"], row["high"], row["low"], row["close"]
                color = "green" if c >= o else "red"
                ax.vlines(t, l, h, linewidth=1)
                ax.vlines(t, o, c, linewidth=3, color=color)
            ax.set_title("Trendlines & Breakouts (M15) — Bot Scheme")
            ax.grid(True, alpha=0.3)
            fig.autofmt_xdate()
            fig.savefig(buf, format="png", bbox_inches="tight")
            plt.close(fig)
        buf.seek(0)
        return buf

    idxs = list(main_line.touch_indices)
    if main_break_idx is not None:
        idxs.append(main_break_idx)

    idx_min = max(min(idxs) - 20, 0)
    idx_max = min(max(idxs) + 20, len(df) - 1)

    if idx_max - idx_min + 1 > bars:
        center = max(idxs)
        half = bars // 2
        idx_min = max(center - half, 0)
        idx_max = min(idx_min + bars - 1, len(df) - 1)

    sub = df.iloc[idx_min : idx_max + 1]

    swing_lows, swing_highs = find_swings(df)
    swing_lows = [i for i in swing_lows if idx_min <= i <= idx_max]
    swing_highs = [i for i in swing_highs if idx_min <= i <= idx_max]

    with _PLOT_LOCK:
        fig, ax = plt.subplots(figsize=(10, 6))

        for t, row in sub.iterrows():
            o, h, l, c = row["open"], row["high"], row["low"], row["close"]
            color = "green" if c >= o else "red"
            ax.vlines(t, l, h, linewidth=1)
            ax.vlines(t, o, c, linewidth=3, color=color)

        first_low = True
        for i in swing_lows:
            t = df.index[i]
            price = df["low"].iloc[i]
            ax.scatter(
                t,
                price,
                s=30,
                color="tab:orange",
                zorder=4,
                label="Swing Low" if first_low else None,
            )
            first_low = False

        first_high = True
        for i in swing_highs:
            t = df.index[i]
            price = df["high"].iloc[i]
            ax.scatter(
                t,
                price,
                s=30,
                color="tab:green",
                zorder=4,
                label="Swing High" if first_high else None,
            )
            first_high = False

        times = sub.index
        ys = [price_on_line(main_line.slope, main_line.intercept, t) for t in times]
        ax.plot(
            times,
            ys,
            linewidth=3,
            color="blue",
            label="Trendline",
        )

        first_touch = True
        for k in main_line.touch_indices:
            if not (idx_min <= k <= idx_max):
                continue
            t = df.index[k]
            price = df["low"].iloc[k] if main_line.direction == "up" else df["high"].iloc[k]
            ax.scatter(
                t,
                price,
                s=60,
                color="tab:red",
                zorder=5,
                label="Touch" if first_touch else None,
            )
            first_touch = False

        first_break = True
        for sig in signals or []:
            if sig.line is not main_line:
                continue
            k = sig.break_index
            if not (idx_min <= k <= idx_max):
                continue
            t = df.index[k]
            price = df["close"].iloc[k]
            ax.scatter(
                t,
                price,
                marker="*",
                s=160,
                color="yellow",
                edgecolor="black",
                zorder=6,
                label="Breakout" if first_break else None,
            )
            first_break = False

        ax.set_title("Trendlines & Breakouts (M15) — Bot Scheme")
        ax.grid(True, alpha=0.3)
        fig.autofmt_xdate()

        handles, labels = ax.get_legend_handles_labels()
        if handles:
            ax.legend(loc="upper left")

        fig.savefig(buf, format="png", bbox_inches="tight")
        plt.close(fig)

    buf.seek(0)
    return buf


def analyze_symbol_full_exch(
    exchange: ccxt.Exchange,
    exch_id: str,
    symbol_raw: str,
):
    symbol = normalize_symbol(symbol_raw)
    tf = "15m"

    df = fetch_ohlc(exchange, symbol, timeframe=tf, limit=500)
    if df.empty:
        text = f"Failed to fetch data for {html_escape(symbol_raw)} ({exchange_label(exch_id)})."
        return df, [], [], text

    lines = detect_trendlines(df)
    signals = find_breakouts(df, lines, use_volume_filter=True)

    sym_tv = linkify_symbol(symbol, exch_id)
    parts: list[str] = []

    parts.append(
        f"📊 [{exchange_label(exch_id)}] {sym_tv} • TF={tf}\n"
        f"Bars: {len(df)}, period: {to_msk(df.index[0]):%d.%m %H:%M} → {to_msk(df.index[-1]):%d.%m %H:%M}\n"
        f"Trendlines found: {len(lines)}, breakouts: {len(signals)}\n"
    )

    if not lines:
        parts.append("📐 No valid trendlines found.")
        return df, lines, signals, "\n".join(parts)

    parts.append("📐 Trendlines (max 10):")
    for line in lines[:10]:
        i, j = line.anchor_indices
        t_i, t_j = df.index[i], df.index[j]
        p_i = df["low"].iloc[i] if line.direction == "up" else df["high"].iloc[i]
        p_j = df["low"].iloc[j] if line.direction == "up" else df["high"].iloc[j]
        arrow = "⬆️" if line.direction == "up" else "⬇️"
        parts.append(
            f"• {arrow} {line.direction} | "
            f"{to_msk(t_i):%d.%m %H:%M} ({p_i:.4f}) → {to_msk(t_j):%d.%m %H:%M} ({p_j:.4f}) | "
            f"touches={len(line.touch_indices)}"
        )

    if signals:
        parts.append("\n🚨 Breakouts:")
        for s in signals[:10]:
            parts.append("• " + format_signal_line(df, s))
    else:
        parts.append("\n🚫 No breakouts with volume filter.")

    return df, lines, signals, "\n".join(parts)


def analyze_symbol_full(symbol_raw: str):
    symbol = normalize_symbol(symbol_raw)
    tf = "15m"

    df = fetch_ohlc(BYBIT, symbol, timeframe=tf, limit=500)
    if df.empty:
        text = f"Failed to fetch data for {html_escape(symbol_raw)} (Bybit)."
        return df, [], [], text

    lines = detect_trendlines(df)
    signals = find_breakouts(df, lines, use_volume_filter=True)

    sym_tv = linkify_symbol(symbol, "bybit")
    parts: list[str] = []

    parts.append(
        f"📊 [{exchange_label('bybit')}] {sym_tv} • TF={tf}\n"
        f"Bars: {len(df)}, period: {to_msk(df.index[0]):%d.%m %H:%M} → {to_msk(df.index[-1]):%d.%m %H:%M}\n"
        f"Trendlines found: {len(lines)}, breakouts: {len(signals)}\n"
    )

    if not lines:
        parts.append("📐 No valid trendlines found.")
        return df, lines, signals, "\n".join(parts)

    parts.append("📐 Trendlines (max 10):")
    for line in lines[:10]:
        i, j = line.anchor_indices
        t_i = df.index[i]
        t_j = df.index[j]
        p_i = df["low"].iloc[i] if line.direction == "up" else df["high"].iloc[i]
        p_j = df["low"].iloc[j] if line.direction == "up" else df["high"].iloc[j]
        arrow = "⬆️" if line.direction == "up" else "⬇️"
        parts.append(
            f"• {arrow} {line.direction} | "
            f"anchors: {to_msk(t_i):%d.%m %H:%M} ({p_i:.4f}) → {to_msk(t_j):%d.%m %H:%M} ({p_j:.4f}) | "
            f"touches={len(line.touch_indices)}"
        )

    if len(lines) > 10:
        parts.append(f"…and {len(lines) - 10} more lines hidden.\n")

    if signals:
        parts.append("\n🚨 Breakouts (with volume filter):")
        for s in signals[:10]:
            parts.append("• " + format_signal_line(df, s))
        if len(signals) > 10:
            parts.append(f"…and {len(signals) - 10} more breakouts hidden.")
    else:
        parts.append("\n🚫 No breakouts with volume filter.")

    return df, lines, signals, "\n".join(parts)


def analyze_symbol_for_market_scan(
    exch_id: str,
    exchange: ccxt.Exchange,
    symbol: str,
) -> Dict[str, Any]:
    tf = "15m"
    df = fetch_ohlc(exchange, symbol, timeframe=tf, limit=500)
    if df.empty:
        return {"exchange": exch_id, "symbol": symbol, "error": "no_data"}

    try:
        corr = compute_btc_correlation(
            exch_id, exchange, df, timeframe=tf, window_bars=BTC_CORR_WINDOW_BARS
        )
    except Exception as e:
        LOG.warning(f"Corr calc failed {exch_id} {symbol}: {e}")
        corr = None

    if corr is not None and corr >= BTC_CORR_THRESHOLD:
        return {"exchange": exch_id, "symbol": symbol, "lines": 0, "signals": []}

    lines = detect_trendlines(df)
    if not lines:
        return {"exchange": exch_id, "symbol": symbol, "lines": 0, "signals": []}

    signals = find_breakouts(df, lines, use_volume_filter=True)

    short_signals: list[Dict[str, Any]] = []
    for s in signals:
        t = df.index[s.break_index]
        price = df["close"].iloc[s.break_index]
        vol = df["volume"].iloc[s.break_index] if "volume" in df.columns else float("nan")
        short_signals.append(
            {
                "time": to_msk(t).strftime("%d.%m %H:%M"),
                "ts": t.timestamp(),
                "price": float(price),
                "volume": float(vol) if np.isfinite(vol) else None,
                "side": s.side,
                "direction": s.line.direction,
                "touches": len(s.line.touch_indices),
            }
        )

    return {
        "exchange": exch_id,
        "symbol": symbol,
        "lines": len(lines),
        "signals": short_signals,
    }


def apply_preset(name: str) -> str | None:
    global SWING_WIDTH, SWING_DEPTH_PCT, MIN_BARS_BETWEEN_SWINGS, MAX_LINE_AGE
    global MIN_REL_MOVE, MAX_REL_MOVE, TOUCH_TOL_PCT, BREAK_TOL_PCT
    global BREAK_VOL_WINDOW, BREAK_VOL_MULT

    name = name.lower()

    if name == "aggressive":
        SWING_WIDTH = 3
        SWING_DEPTH_PCT = 0.002
        MIN_BARS_BETWEEN_SWINGS = 8
        MAX_LINE_AGE = 150
        MIN_REL_MOVE = 0.0015
        MAX_REL_MOVE = 0.5
        TOUCH_TOL_PCT = 0.006
        BREAK_TOL_PCT = 0.006
        BREAK_VOL_WINDOW = 30
        BREAK_VOL_MULT = 1.2
        return "Aggressive (default)"

    if name == "standard":
        SWING_WIDTH = 4
        SWING_DEPTH_PCT = 0.003
        MIN_BARS_BETWEEN_SWINGS = 12
        MAX_LINE_AGE = 120
        MIN_REL_MOVE = 0.002
        MAX_REL_MOVE = 0.4
        TOUCH_TOL_PCT = 0.004
        BREAK_TOL_PCT = 0.004
        BREAK_VOL_WINDOW = 50
        BREAK_VOL_MULT = 1.5
        return "Standard"

    return None


async def _analyze_symbol_async(
    exch_id: str,
    exchange: ccxt.Exchange,
    symbol: str,
) -> Dict[str, Any]:
    async with SEM:
        return await asyncio.to_thread(
            analyze_symbol_for_market_scan,
            exch_id,
            exchange,
            symbol,
        )


async def run_full_market_scan(progress_cb, context, mode: str = "manual") -> Dict[str, Any]:
    exchanges_info = [
        ("bybit", BYBIT),
        ("binance", BINANCE),
    ]

    syms_with_exch: list[tuple[str, ccxt.Exchange, str]] = []
    total_markets = 0

    for exch_id, exchange in exchanges_info:
        syms = get_top_usdt_swaps_by_volume(
            exchange,
            limit=SCAN_LIMIT,
            min_daily_usd=MIN_DAILY_USD,
        )
        if syms:
            for s in syms:
                syms_with_exch.append((exch_id, exchange, s))
            total_markets += len(syms)

    if not syms_with_exch:
        return {"markets": 0, "blocks": [], "unique_signals": 0}

    await progress_cb(
        f"⏳ Scanning markets (M15)… total {total_markets} (Bybit + Binance)."
    )

    tasks = [
        _analyze_symbol_async(ex_id, exch, sym)
        for (ex_id, exch, sym) in syms_with_exch
    ]

    results: list[Dict[str, Any]] = []
    processed = 0
    raw_total_signals = 0

    for fut in asyncio.as_completed(tasks):
        res = await fut
        processed += 1
        results.append(res)

        if res.get("signals"):
            raw_total_signals += len(res["signals"])

        if processed % 8 == 0:
            await progress_cb(
                f"⏳ Scan… {processed}/{total_markets}, breakouts found: {raw_total_signals}"
            )

    hits = [r for r in results if r.get("signals")]
    if not hits:
        return {"markets": total_markets, "blocks": [], "unique_signals": 0}

    now_utc = datetime.utcnow().replace(tzinfo=pytz.UTC)

    if mode == "manual":
        now_msk = now_utc.astimezone(MSK_TZ)
        start_msk = now_msk.replace(hour=0, minute=0, second=0, microsecond=0)
        cutoff_ts = start_msk.astimezone(pytz.UTC).timestamp()
    else:
        cutoff_ts = now_utc.timestamp() - AUTO_WINDOW_HOURS * 3600

    global AUTO_SEEN_KEYS

    filtered_blocks: list[Dict[str, Any]] = []
    unique_total_signals = 0
    used_symbols: set[str] = set()

    for r in hits:
        exch_id = r["exchange"]
        sym = r["symbol"]
        sigs = r["signals"]

        symbol_key = ccxt_symbol_to_ticker(sym)

        if symbol_key in used_symbols:
            continue

        sigs_recent = [
            s for s in sigs
            if s.get("ts") is not None and s["ts"] >= cutoff_ts
        ]
        if not sigs_recent:
            continue

        if mode == "auto":
            new_sigs: list[Dict[str, Any]] = []
            for s in sigs_recent:
                key = (symbol_key, s["side"], s["direction"], s["touches"], s["ts"])
                if key in AUTO_SEEN_KEYS:
                    continue
                AUTO_SEEN_KEYS.add(key)
                new_sigs.append(s)
        else:
            new_sigs = sigs_recent

        if not new_sigs:
            continue

        new_sigs.sort(key=lambda ss: ss["ts"], reverse=True)

        filtered_blocks.append(
            {
                "exchange": exch_id,
                "symbol": sym,
                "lines": r["lines"],
                "signals": new_sigs,
            }
        )

        used_symbols.add(symbol_key)
        unique_total_signals += len(new_sigs)

    if not filtered_blocks:
        return {"markets": total_markets, "blocks": [], "unique_signals": 0}

    def latest_ts(block: Dict[str, Any]) -> float:
        sigs = block["signals"]
        return max(s.get("ts", 0) for s in sigs) if sigs else 0.0

    filtered_blocks.sort(key=latest_ts, reverse=True)

    return {
        "markets": total_markets,
        "blocks": filtered_blocks,
        "unique_signals": unique_total_signals,
    }


async def autoscan_heartbeat_job(context: ContextTypes.DEFAULT_TYPE):
    chat_id = context.job.chat_id

    preset_code = context.chat_data.get("preset", "aggressive")

    if preset_code == "aggressive":
        preset_label = "Aggressive (default)"
    elif preset_code == "standard":
        preset_label = "Standard"
    else:
        preset_label = "Aggressive (default)"

    now_utc = datetime.utcnow().replace(tzinfo=pytz.UTC)
    now_msk = now_utc.astimezone(MSK_TZ)
    time_str = now_msk.strftime("%H:%M")

    text = (
        f"🧪 Heartbeat ({time_str} MSK)\n"
        f"Autoscan preset: {preset_label}"
    )

    try:
        await context.bot.send_message(
            chat_id,
            text,
            disable_web_page_preview=True,
        )
    except Exception as e:
        LOG.warning(f"Heartbeat send error: {e}")


async def auto_scan_job(context: ContextTypes.DEFAULT_TYPE):
    preset = context.chat_data.get("preset")
    if preset:
        apply_preset(preset)

    chat_id = context.job.chat_id

    async def progress_cb(text: str):
        return

    try:
        scan = await run_full_market_scan(progress_cb, context, mode="auto")
    except Exception as e:
        LOG.exception("auto_scan_job error")
        return

    markets = scan.get("markets", 0)
    blocks = scan.get("blocks", [])
    unique_signals = scan.get("unique_signals", 0)

    LOG.info(
        f"Autoscan result: markets={markets}, symbols_with_signals={len(blocks)}, unique_signals={unique_signals}"
    )

    for block in blocks:
        exch_id = block["exchange"]
        sym = block["symbol"]
        lines_count = block["lines"]
        sigs = block["signals"]

        sym_tv = linkify_symbol(sym, exch_id)
        ex_label = exchange_label(exch_id)

        parts: list[str] = []
        parts.append(
            f"🔍 [{ex_label}] {sym_tv} — trendlines={lines_count}, breakouts={len(sigs)}"
        )
        for s in sigs[:4]:
            side_emoji = "🟢" if s["side"] == "long" else "🔴"
            arrow_emoji = "⬆️" if s["side"] == "long" else "⬇️"
            vol_txt = f"{int(s['volume'])}" if s["volume"] is not None else "—"
            line_txt = (
                "along an uptrend line" if s["direction"] == "up" else "along a downtrend line"
            )
            parts.append(
                f"• {side_emoji} {s['side']} {arrow_emoji} | {s['time']} | "
                f"price={s['price']:.4f} | vol={vol_txt} | touches={s['touches']} | {line_txt}"
            )

        text = "\n".join(parts)

        ticker = ccxt_symbol_to_ticker(sym)
        keyboard = InlineKeyboardMarkup(
            [[InlineKeyboardButton("🖼 Chart", callback_data=f"img:{exch_id}:{ticker}")]]
        )

        await context.bot.send_message(
            chat_id,
            text,
            parse_mode=ParseMode.HTML,
            disable_web_page_preview=True,
            reply_markup=keyboard,
        )


def make_main_reply_keyboard(chat_data, context=None, chat_id=None):
    if context is None:
        return ReplyKeyboardMarkup(
            [["Scan"], ["🔴 Autoscan"], ["⚙️ Preset"]],
            resize_keyboard=True,
        )

    if chat_id is None:
        chat_id = chat_data.get("chat_id")

    is_active = False

    if getattr(context, "application", None) and chat_id:
        job_queue = context.application.job_queue
        jobs = job_queue.get_jobs_by_name(f"autoscan_{chat_id}")
        if jobs:
            is_active = True

    auto_text = "🟢 Autoscan" if is_active else "🔴 Autoscan"

    keyboard = [
        ["Scan"],
        [auto_text],
        ["⚙️ Preset"],
    ]
    return ReplyKeyboardMarkup(keyboard, resize_keyboard=True)


def save_autoscan_state(chat_id: int, preset: str, action: str = "start"):
    try:
        if os.path.exists(AUTOSCAN_STATE_FILE):
            with open(AUTOSCAN_STATE_FILE, "r") as f:
                state_data = json.load(f)
        else:
            state_data = {"active_autoscans": []}

        if action == "start":
            found = False
            for i, chat_info in enumerate(state_data["active_autoscans"]):
                if chat_info.get("chat_id") == chat_id:
                    state_data["active_autoscans"][i] = {
                        "chat_id": chat_id,
                        "preset": preset,
                        "last_updated": datetime.utcnow().isoformat(),
                    }
                    found = True
                    break
            if not found:
                state_data["active_autoscans"].append(
                    {
                        "chat_id": chat_id,
                        "preset": preset,
                        "last_updated": datetime.utcnow().isoformat(),
                    }
                )
        else:
            state_data["active_autoscans"] = [
                chat_info
                for chat_info in state_data["active_autoscans"]
                if chat_info.get("chat_id") != chat_id
            ]

        with open(AUTOSCAN_STATE_FILE, "w") as f:
            json.dump(state_data, f, indent=2)

        LOG.debug(f"Saved autoscan state for chat_id {chat_id}: {action}")
    except Exception as e:
        LOG.error(f"Failed to save autoscan state: {e}")


def load_active_autoscans() -> list:
    try:
        if not os.path.exists(AUTOSCAN_STATE_FILE):
            return []

        with open(AUTOSCAN_STATE_FILE, "r") as f:
            state_data = json.load(f)

        return state_data.get("active_autoscans", [])
    except Exception as e:
        LOG.error(f"Failed to load autoscan state: {e}")
        return []


async def restore_autoscans_on_boot(application: Application):
    try:
        state_data = load_active_autoscans()
        if not state_data:
            LOG.info("No active autoscans to restore.")
            return

        LOG.info(f"Restoring autoscan for {len(state_data)} chats")

        for chat_info in state_data:
            chat_id = chat_info.get("chat_id")
            preset = chat_info.get("preset", "aggressive")

            if not chat_id:
                continue

            job_queue = application.job_queue
            existing_jobs = job_queue.get_jobs_by_name(f"autoscan_{chat_id}")

            if existing_jobs:
                LOG.info(f"Autoscan already running for chat_id {chat_id}")
                continue

            apply_preset(preset)

            first_delay = 30

            job_scan = job_queue.run_repeating(
                auto_scan_job,
                interval=300,
                first=first_delay,
                chat_id=chat_id,
                name=f"autoscan_{chat_id}",
            )

            job_heartbeat = job_queue.run_repeating(
                autoscan_heartbeat_job,
                interval=3600,
                first=seconds_until_next_hour(),
                chat_id=chat_id,
                name=f"heartbeat_{chat_id}",
            )

            LOG.info(
                f"Restored autoscan for chat_id {chat_id} with preset {preset} "
                f"(jobs: scan={job_scan.name}, hb={job_heartbeat.name})"
            )

    except Exception as e:
        LOG.error(f"Error while restoring autoscans: {e}")


async def cmd_preset(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if not context.args:
        await update.message.reply_text(
            "Usage:\n"
            "/preset aggressive (default, more signals)\n"
            "/preset standard (stricter, fewer signals)"
        )
        return

    name = context.args[0].lower()
    label = apply_preset(name)

    if label is None:
        await update.message.reply_text(
            "Unknown preset. Available:\n"
            "• aggressive (default, more signals)\n"
            "• standard (stricter, fewer signals)"
        )
        return

    context.chat_data["preset"] = name

    await update.message.reply_text(
        f"Trendline settings updated.\nCurrent preset: {label}",
        reply_markup=make_main_reply_keyboard(context.chat_data, context),
    )


async def cmd_preset_menu(update: Update, context: ContextTypes.DEFAULT_TYPE):
    keyboard = InlineKeyboardMarkup(
        [
            [
                InlineKeyboardButton(
                    "🔥 Aggressive (default)", callback_data="preset:aggressive"
                ),
            ],
            [
                InlineKeyboardButton(
                    "⚖️ Standard", callback_data="preset:standard"
                ),
            ],
        ]
    )

    await update.message.reply_text(
        "Choose algorithm preset:\n\n"
        "🔥 Aggressive — more signals (recommended)\n"
        "⚖️ Standard — stricter, fewer signals",
        reply_markup=keyboard,
    )


async def cmd_start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    reply_kb = make_main_reply_keyboard(context.chat_data, context)
    now_msk = datetime.now(MSK_TZ).strftime("%H:%M:%S")

    await update.message.reply_text(
        "Hi! I am a trendline and breakout bot (M15, Bybit + Binance).\n\n"
        "Use the buttons or commands:\n"
        "• Scan — one-time scan of all markets\n"
        "• Autoscan — periodic scan with new signals only\n\n"
        "Markets: Bybit and Binance USDT futures.\n\n"
        "Manual commands:\n"
        "/scan — market scan (Bybit + Binance)\n"
        "/img SYMBOL — chart for a single symbol (Bybit)\n"
        "/autoscan — enable periodic autoscan\n"
        "/stopautoscan — disable autoscan\n"
        "/preset — change sensitivity preset\n\n"
        "Default preset: Aggressive (more signals).\n"
        "You can switch to Standard via /preset standard.\n\n"
        f"Current time (MSK): {now_msk}",
        reply_markup=reply_kb,
    )


async def keyboard_handler(update: Update, context: ContextTypes.DEFAULT_TYPE):
    chat_id = update.effective_chat.id
    context.chat_data["chat_id"] = chat_id

    text = (update.message.text or "").strip().lower()

    if text == "scan":
        await cmd_scan(update, context)
    elif "autoscan" in text:
        job_queue = context.application.job_queue
        jobs = job_queue.get_jobs_by_name(f"autoscan_{chat_id}")
        if len(jobs) > 0:
            await cmd_stop_autoscan(update, context)
        else:
            await cmd_autoscan(update, context)
    elif "preset" in text:
        await cmd_preset_menu(update, context)


async def cmd_scan(update: Update, context: ContextTypes.DEFAULT_TYPE):
    preset = context.chat_data.get("preset")
    if preset:
        apply_preset(preset)

    if context.args:
        symbol_raw = context.args[0]
        msg = await update.message.reply_text(
            f"⏳ Scanning {symbol_raw} on M15 (Bybit)…"
        )
        try:
            df, lines, signals, text = await asyncio.to_thread(
                analyze_symbol_full, symbol_raw
            )
        except Exception as e:
            LOG.exception("scan single error")
            df, lines, signals = pd.DataFrame(), [], []
            text = f"Error during scan: {html_escape(str(e))}"

        ticker = symbol_raw.upper()
        if "/" in ticker:
            ticker = ccxt_symbol_to_ticker(ticker)
        elif not ticker.endswith("USDT"):
            ticker = ticker + "USDT"

        keyboard = InlineKeyboardMarkup(
            [[InlineKeyboardButton("🖼 Chart", callback_data=f"img:bybit:{ticker}")]]
        )

        chunks = chunk_text(text)
        first = True
        for chunk in chunks:
            if first:
                await msg.edit_text(
                    chunk,
                    parse_mode=ParseMode.HTML,
                    disable_web_page_preview=True,
                    reply_markup=keyboard,
                )
                first = False
            else:
                await update.message.reply_html(
                    chunk,
                    disable_web_page_preview=True,
                )

        if not df.empty:
            try:
                buf = await asyncio.to_thread(render_chart, df, lines, signals)
                await update.message.reply_photo(buf)
            except Exception as e:
                LOG.warning(f"render/send chart error: {e}")
        return

    apply_preset("aggressive")
    status = await update.message.reply_text(
        "⏳ Preparing to scan USDT futures (Bybit + Binance)…"
    )

    async def progress_cb(text: str):
        try:
            await status.edit_text(text)
        except Exception:
            pass

    try:
        scan = await run_full_market_scan(progress_cb, context, mode="manual")
    except Exception as e:
        LOG.exception("full market scan error")
        text = f"Error during market scan: {html_escape(str(e))}"
        for chunk in chunk_text(text):
            await update.message.reply_html(
                chunk,
                disable_web_page_preview=True,
            )
        return

    markets = scan.get("markets", 0)
    blocks = scan.get("blocks", [])
    unique_signals = scan.get("unique_signals", 0)

    if markets == 0:
        await status.edit_text(
            "Failed to get market list (Bybit + Binance)."
        )
        return

    if not blocks:
        try:
            await status.delete()
        except Exception:
            pass
        await update.message.reply_text(
            "No breakout signals found for the current day."
        )
        return

    try:
        await status.delete()
    except Exception:
        pass

    for block in blocks:
        exch_id = block["exchange"]
        sym = block["symbol"]
        lines_count = block["lines"]
        sigs = block["signals"]

        sym_tv = linkify_symbol(sym, exch_id)
        ex_label = exchange_label(exch_id)

        parts: list[str] = []
        parts.append(
            f"🔍 [{ex_label}] {sym_tv} — trendlines={lines_count}, breakouts={len(sigs)}"
        )
        for s in sigs[:4]:
            side_emoji = "🟢" if s["side"] == "long" else "🔴"
            arrow_emoji = "⬆️" if s["side"] == "long" else "⬇️"
            vol_txt = f"{int(s['volume'])}" if s["volume"] is not None else "—"
            line_txt = (
                "along an uptrend line" if s["direction"] == "up" else "along a downtrend line"
            )
            parts.append(
                f"• {side_emoji} {s['side']} {arrow_emoji} | {s['time']} | "
                f"price={s['price']:.4f} | vol={vol_txt} | touches={s['touches']} | {line_txt}"
            )

        text = "\n".join(parts)
        ticker = ccxt_symbol_to_ticker(sym)
        keyboard = InlineKeyboardMarkup(
            [[InlineKeyboardButton("🖼 Chart", callback_data=f"img:{exch_id}:{ticker}")]]
        )

        await update.message.reply_html(
            text,
            disable_web_page_preview=True,
            reply_markup=keyboard,
        )


async def cmd_img(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if not context.args:
        await update.message.reply_text(
            "Usage examples:\n"
            "/img BTC\n"
            "/img BTCUSDT"
        )
        return

    raw = context.args[0].upper()

    if "/" not in raw and not raw.endswith("USDT"):
        raw = raw + "USDT"

    msg = await update.message.reply_text(
        f"⏳ Building chart for {raw} (M15, Bybit)…"
        )

    try:
        df, lines, signals, _ = await asyncio.to_thread(analyze_symbol_full, raw)
        if df.empty:
            await msg.edit_text(
                f"Failed to fetch data for {html_escape(raw)} (Bybit)."
            )
            return

        buf = await asyncio.to_thread(render_chart, df, lines, signals)
        try:
            await msg.delete()
        except Exception:
            pass

        await update.message.reply_photo(
            buf,
            caption=f"Trendlines & breakouts for {raw} (M15, Bybit)",
        )
    except Exception as e:
        LOG.exception("img command error")
        await msg.edit_text(
            f"Error while building chart: {html_escape(str(e))}"
        )


async def cmd_autoscan(update: Update, context: ContextTypes.DEFAULT_TYPE):
    chat_id = update.effective_chat.id
    context.chat_data["chat_id"] = chat_id

    preset = context.chat_data.get("preset", "aggressive")
    preset_label = apply_preset(preset) or "Aggressive (default)"

    job_queue = context.application.job_queue
    jobs = job_queue.get_jobs_by_name(f"autoscan_{chat_id}")

    if jobs:
        await update.message.reply_text(
            f"✅ Autoscan is already running.\nPreset: {preset_label}",
            reply_markup=make_main_reply_keyboard(context.chat_data, context),
        )
        return

    autoscan_job = job_queue.run_repeating(
        auto_scan_job,
        interval=300,
        first=seconds_until_next_5m(),
        chat_id=chat_id,
        name=f"autoscan_{chat_id}",
    )

    heartbeat_job = job_queue.run_repeating(
        autoscan_heartbeat_job,
        interval=3600,
        first=seconds_until_next_hour(),
        chat_id=chat_id,
        name=f"heartbeat_{chat_id}",
    )

    context.chat_data["autoscan_job"] = autoscan_job
    context.chat_data["heartbeat_job"] = heartbeat_job

    save_autoscan_state(chat_id, preset, "start")

    await update.message.reply_text(
        f"▶️ Autoscan enabled.\nPreset: {preset_label}",
        reply_markup=make_main_reply_keyboard(context.chat_data, context),
    )


async def cmd_stop_autoscan(update: Update, context: ContextTypes.DEFAULT_TYPE):
    chat_id = update.effective_chat.id

    job_queue = context.application.job_queue

    autoscan_jobs = job_queue.get_jobs_by_name(f"autoscan_{chat_id}")
    for job in autoscan_jobs:
        job.schedule_removal()

    heartbeat_jobs = job_queue.get_jobs_by_name(f"heartbeat_{chat_id}")
    for job in heartbeat_jobs:
        job.schedule_removal()

    context.chat_data.pop("autoscan_job", None)
    context.chat_data.pop("heartbeat_job", None)

    save_autoscan_state(chat_id, "", "stop")

    await update.message.reply_text(
        "🛑 Autoscan disabled.",
        reply_markup=make_main_reply_keyboard(context.chat_data, context),
    )


async def cmd_debug(update: Update, context: ContextTypes.DEFAULT_TYPE):
    chat_id = update.effective_chat.id

    job_queue = context.application.job_queue
    autoscan_jobs = job_queue.get_jobs_by_name(f"autoscan_{chat_id}")
    heartbeat_jobs = job_queue.get_jobs_by_name(f"heartbeat_{chat_id}")

    active_scans = load_active_autoscans()

    text = (
        f"📊 Autoscan status for chat_id: {chat_id}\n"
        f"• Autoscan jobs: {len(autoscan_jobs)}\n"
        f"• Heartbeat jobs: {len(heartbeat_jobs)}\n"
        f"• In state file: {len([x for x in active_scans if x.get('chat_id') == chat_id])}\n"
        f"• Current preset: {context.chat_data.get('preset', 'aggressive')}\n"
    )

    await update.message.reply_text(text)


async def on_preset_button(update: Update, context: ContextTypes.DEFAULT_TYPE):
    query = update.callback_query
    data = query.data or ""
    await query.answer()

    parts = data.split(":")
    if len(parts) != 2:
        return

    _, preset = parts

    label = apply_preset(preset.lower())
    if label is None:
        await query.message.reply_text("Error: unknown preset.")
        return

    context.chat_data["preset"] = preset.lower()

    try:
        await query.message.edit_text(f"Preset set to: {label}")
    except Exception:
        pass


async def on_img_button(update: Update, context: ContextTypes.DEFAULT_TYPE):
    query = update.callback_query
    data = query.data or ""
    await query.answer()

    parts = data.split(":")
    if len(parts) != 3:
        return

    _, exch_id, ticker = parts
    exch_id = exch_id.lower()
    ticker = ticker.upper()

    msg = await query.message.reply_text(
        f"⏳ Building chart for {ticker} (M15, {exchange_label(exch_id)})…"
    )

    try:
        exchange = BYBIT if exch_id == "bybit" else BINANCE

        df, lines, signals, _ = await asyncio.to_thread(
            analyze_symbol_full_exch,
            exchange,
            exch_id,
            ticker,
        )

        if df.empty:
            await msg.edit_text(
                f"Failed to fetch data for {html_escape(ticker)} ({exchange_label(exch_id)})."
            )
            return

        buf = await asyncio.to_thread(render_chart, df, lines, signals)
        try:
            await msg.delete()
        except Exception:
            pass

        await query.message.reply_photo(
            buf,
            caption=f"Trendlines & breakouts for {ticker} (M15, {exchange_label(exch_id)})",
        )
    except Exception as e:
        LOG.exception("img button error")
        await msg.edit_text(f"Error: {html_escape(str(e))}")


def build_application() -> Application:
    builder = Application.builder().token(TG_TOKEN)
    if PROXY_URL:
        builder.proxy(PROXY_URL)
    app = builder.build()
    return app


def main():
    if not TG_TOKEN:
        LOG.error("TG_TOKEN is not set. Exiting.")
        raise SystemExit(1)

    app = build_application()

    app.add_handler(CommandHandler("start", cmd_start))
    app.add_handler(CommandHandler("scan", cmd_scan))
    app.add_handler(CommandHandler("img", cmd_img))
    app.add_handler(CommandHandler("autoscan", cmd_autoscan))
    app.add_handler(CommandHandler("stopautoscan", cmd_stop_autoscan))
    app.add_handler(CommandHandler("preset", cmd_preset))
    app.add_handler(CommandHandler("debug", cmd_debug))

    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, keyboard_handler))

    app.add_handler(CallbackQueryHandler(on_preset_button, pattern=r"^preset:"))
    app.add_handler(CallbackQueryHandler(on_img_button, pattern=r"^img:"))

    async def _post_init(application: Application):
        await restore_autoscans_on_boot(application)

    app.post_init = _post_init

    LOG.info("🤖 Trendline breakout bot started.")
    app.run_polling(drop_pending_updates=True)


if __name__ == "__main__":
    main()
