import math
import os
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import yfinance as yf
import streamlit as st
import os
import json
import glob
from datetime import date
import scanner_config as cfg
import scanner as sc  # 기존 scanner.py 
import plotly.graph_objects as go
import sys
import subprocess
import subprocess, sys, time
# (app.py) 파일 상단 근처
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SNAPSHOT_PATTERN = os.path.join(BASE_DIR, "scan_snapshot_*.json")

# ---------- app meta ----------
APP_VERSION = "2026-02-10_v2"  # 너가 UI 수정할 때마다 날짜/버전만 바꿔도 캐시가 자연스럽게 분리됨

def hard_refresh():
    # 캐시/세션 정리 후 재실행
    st.cache_data.clear()
    st.session_state.clear()
    st.rerun()

def _should_drop_today_bar_us() -> bool:
    try:
        et = datetime.now(ZoneInfo("America/New_York"))
        if et.weekday() >= 5:
            return False
        if (et.hour > 16) or (et.hour == 16 and et.minute >= 20):
            return False
        return True
    except Exception:
        return True


def _drop_today_bar_if_needed(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        return df

    try:
        if not _should_drop_today_bar_us():
            return df

        et_today = datetime.now(ZoneInfo("America/New_York")).date()
        last_dt = pd.to_datetime(df.index[-1]).date()
        if last_dt >= et_today:
            return df.iloc[:-1].copy()
    except Exception:
        pass

    return df


# ---------- helpers ----------

# ---------- helpers ----------

def fetch_price(ticker: str, lookback_days: int, cache_buster: str,
                min_rows: int = 120, retries: int = 2):

    """
    안정형 데이터 다운로드
    - 최소 봉수 확보(min_rows)
    - 부족하면 자동 재다운로드(retries)
    - 장중 미완성 봉 제거
    """

    ticker = str(ticker).upper().strip()

    for attempt in range(retries + 1):
        try:
            end = datetime.utcnow().date()
            start = end - timedelta(days=int(lookback_days * 1.8))  # 휴일 대비 여유 확보

            df = yf.download(
                ticker,
                start=str(start),
                end=str(end + timedelta(days=1)),
                interval="1d",
                auto_adjust=False,
                progress=False,
                threads=True,
            )

            if df is None or df.empty:
                continue

            # multiindex 제거
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(0)

            df = df.dropna(subset=["Open", "High", "Low", "Close", "Volume"]).copy()

            # 장중 봉 제거
            df = _drop_today_bar_if_needed(df)

            # 최소 봉수 확보
            if len(df) >= min_rows:
                return df

        except Exception:
            pass

        # 재시도 대기 (yfinance rate limit 방지)
        time.sleep(0.6 + attempt * 0.6)

    # 여기까지 오면 실패 → 마지막이라도 반환
    if df is not None and not df.empty:
        return df

    return None




# ---------- UI helpers ----------
# =========================
# Charts (SPY/QQQ/USDKRW) + TopPick BUY Performance Tracker
# =========================

TRACKER_CSV = "top_pick_buy_tracker.csv"

def _load_snapshot(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

def _records_to_df(records) -> pd.DataFrame:
    if not records:
        return pd.DataFrame()
    return pd.DataFrame.from_records(records)



def get_latest_snapshot(pattern: str | None = None) -> str | None:
    # ✅ Streamlit CWD와 무관하게 app.py 위치 기준으로 찾기
    pat = pattern or SNAPSHOT_PATTERN
    files = sorted(glob.glob(pat))
    if not files:
        return None
    return files[-1]



def load_scan_snapshot(path: str) -> dict:
    snap = _load_snapshot(path)

    # scanner.py save_scan_snapshot() 스키마 그대로 복원
    out = {
        "run_date": snap.get("run_date"),
        "market_state": snap.get("market_state") or {},
        "out_csv": snap.get("out_csv"),
        "counts": snap.get("counts") or {},

        "df_all": _records_to_df(snap.get("df_all", [])),
        "buy_df": _records_to_df(snap.get("buy_df", [])),
        "watch_df": _records_to_df(snap.get("watch_df", [])),
        "top_picks": _records_to_df(snap.get("top_picks", [])),
        "risk_df": _records_to_df(snap.get("risk_df", [])),
        "recos_df": _records_to_df(snap.get("recos_df", [])),
    }
    return out

def _ensure_dt(x):
    try:
        return pd.to_datetime(x).date()
    except Exception:
        return None

def _get_usdkrw_df(lookback_days: int = 240):
    for fx_ticker in ["KRW=X", "USDKRW=X"]:
        df = fetch_price(fx_ticker, lookback_days, APP_VERSION, min_rows=60, retries=2)
        if df is not None and not df.empty:
            df = df.copy()
            df["Ticker"] = fx_ticker
            return df
    return None


def add_mas(df: pd.DataFrame, windows=(10, 20, 50)):
    out = df.copy()
    c = out["Close"]
    for w in windows:
        out[f"SMA{w}"] = c.rolling(w).mean()
    return out

def plot_candles(
    df: pd.DataFrame,
    title: str,
    *,
    chart_key: str,          # ✅ Streamlit element key (자리 고정)
    months: int = 3,         # ✅ 기본 3개월
    kind: str = "line",      # "line" | "candle"
    show_ma: bool = False,   # ✅ 기본 MA 숨김
):
    if df is None or df.empty:
        st.warning(f"{title}: 데이터 없음")
        return

    # 거래일 기준 대략 22일/월
    n = max(22 * int(months), 22)
    d = df.tail(n).copy()

    fig = go.Figure()

    if kind == "candle":
        fig.add_trace(go.Candlestick(
            x=d.index,
            open=d["Open"], high=d["High"], low=d["Low"], close=d["Close"],
            name="OHLC"
        ))
    else:
        fig.add_trace(go.Scatter(
            x=d.index,
            y=d["Close"],
            mode="lines",
            name="Close",
        ))

    # (선택) 이동평균 표시
    if show_ma:
        d2 = add_mas(d, windows=(10, 20, 50))
        for w in (10, 20, 50):
            fig.add_trace(go.Scatter(
                x=d2.index,
                y=d2[f"SMA{w}"],
                mode="lines",
                name=f"SMA{w}"
            ))

    fig.update_layout(
        title=title,
        xaxis_title="Date",
        yaxis_title="Price",
        height=320,
        margin=dict(l=10, r=10, t=40, b=10),
        xaxis_rangeslider_visible=False if kind == "candle" else True,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )

    # ✅ key 고정이 핵심 (차트 “밀림/자리바뀜” 방지)
    st.plotly_chart(fig, use_container_width=True, key=chart_key)



def load_tracker(path=TRACKER_CSV):
    if not os.path.exists(path):
        return pd.DataFrame(columns=[
            "Ticker","SignalDate","EntryDate","EntryPrice",
            "StopPrice",  # ✅ 추가
            "Status","DaysHeld","LastBarDate",
            "ExitDate","ExitPrice","ReturnPct","ExitReason"
        ])

    df = pd.read_csv(path)
    # ✅ (추가) 예전 CSV 호환: StopPrice 없으면 생성
    if "StopPrice" not in df.columns:
        df["StopPrice"] = np.nan
    # 타입 정리
    for c in ["SignalDate","EntryDate","LastBarDate","ExitDate"]:
        if c in df.columns:
            df[c] = pd.to_datetime(df[c], errors="coerce").dt.date
    for c in ["EntryPrice","ExitPrice","ReturnPct"]:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    if "DaysHeld" in df.columns:
        df["DaysHeld"] = pd.to_numeric(df["DaysHeld"], errors="coerce").fillna(0).astype(int)
    return df

def save_tracker(df: pd.DataFrame, path=TRACKER_CSV):
    df = df.copy()
    df.to_csv(path, index=False, encoding="utf-8-sig")

def _entry_price_prev_close(ticker: str):
    """
    '매수 신호가 나온 후 전일 종가' = 시그널이 나온 날의 전일 종가
    즉: 오늘 신호면 df[-2] Close를 EntryPrice로 사용.
    """
    df = fetch_price(ticker, lookback_days=240, cache_buster=APP_VERSION)  # ✅ 120 -> 240(여유)
    if df is None or df.empty or len(df) < 3:
        return None, None, None

    # ✅ 트래커는 지표(df2) 불필요: 원본 df로 충분
    signal_date = _ensure_dt(df.index[-1])
    entry_date  = _ensure_dt(df.index[-2])
    entry_price = float(df["Close"].iloc[-2])  # 전일 종가

    return entry_price, signal_date, entry_date



def _current_close(ticker: str):
    df = fetch_price(ticker, lookback_days=120, cache_buster=APP_VERSION)  # ✅ 60 -> 120(여유)
    if df is None or df.empty or len(df) < 2:
        return None, None

    return float(df["Close"].iloc[-1]), _ensure_dt(df.index[-1])


def _exit_signal_from_scanner(ticker: str, shares: float = 1.0, avg_price: float = 1.0):
    """
    보유 포지션 exit 시그널:
      - holding_risk_review가 SELL_TRAIL / SELL_TREND / TAKE_PROFIT 이면 exit
    """
    df = fetch_price(ticker, lookback_days=240, cache_buster=APP_VERSION)
    if df is None or df.empty or len(df) < 140:
        return None, None

    df2 = build_df2(df)
    if df2 is None or df2.empty or len(df2) < 140:
        return None, None

    r = sc.holding_risk_review(df2, ticker, shares, avg_price)
    action = r.get("Action")
    reason = r.get("Reason")
    if action in ("SELL_TRAIL", "SELL_TREND", "TAKE_PROFIT"):
        return action, reason
    return None, None

from typing import List
def update_tracker_with_today(top3_buy_tickers: List[str], max_hold_days: int = 15):
    """
    - TOP PICK3 중 BUY 신호가 나온 종목을 '추적 시작'
    - 추적 중인 종목은 매일 수익률 업데이트
    - 15거래일 도달 OR 손절(Stop) OR 매도/익절 시그널 발생 시 종료(표에서 제거)
    """
    tr = load_tracker()
    

    # 오늘 날짜 기준(데이터 마지막 날짜를 오늘로 간주)
    today = datetime.utcnow().date()

    if tr.empty:
        tr = pd.DataFrame(columns=[
            "Ticker","SignalDate","EntryDate","EntryPrice",
            "StopPrice",
            "Status","DaysHeld","LastBarDate",
            "ExitDate","ExitPrice","ReturnPct","ExitReason"
        ])

    # 1) 신규 엔트리 추가 (Status=OPEN)
    for t in top3_buy_tickers:
        t = str(t).upper().strip()
        if not t:
            continue

        # 이미 OPEN이면 스킵
        already_open = (not tr.empty) and ((tr["Ticker"] == t) & (tr["Status"] == "OPEN")).any()
        if already_open:
            continue

        entry_price, signal_date, entry_date = _entry_price_prev_close(t)
        if entry_price is None or signal_date is None or entry_date is None:
            continue

        # 같은 signal_date로 이미 기록된 경우 스킵(중복 방지)
        dup_mask = (tr["Ticker"] == t) & (tr["SignalDate"] == signal_date) if (not tr.empty) else None
        dup = (dup_mask is not None) and dup_mask.any()

        if dup:
            # ✅ (추가) 중복이더라도 StopPrice가 비어있으면 채워주기(보정)
            try:
                dup_idx = tr.index[dup_mask][0]
                if ("StopPrice" not in tr.columns) or pd.isna(tr.loc[dup_idx, "StopPrice"]):
                    df_for_stop = fetch_price(t, lookback_days=240, cache_buster=APP_VERSION)
                    if df_for_stop is not None and not df_for_stop.empty and len(df_for_stop) >= 140:
                        df2_for_stop = build_df2(df_for_stop)
                        entry_sig, *_ = sc.decide_entry(df2_for_stop)
                        if str(entry_sig).startswith("BUY_"):
                            plan = sc.calc_trade_plan(df2_for_stop, entry_sig)
                            if plan and plan.get("StopPrice") is not None:
                                tr.loc[dup_idx, "StopPrice"] = float(plan["StopPrice"])
            except Exception:
                pass
            continue

        # ✅ (추가) 신규 등록 시 StopPrice 계산
        stop_price = np.nan
        try:
            df_for_stop = fetch_price(t, lookback_days=240, cache_buster=APP_VERSION)
            if df_for_stop is not None and not df_for_stop.empty and len(df_for_stop) >= 140:
                df2_for_stop = build_df2(df_for_stop)
                entry_sig, *_ = sc.decide_entry(df2_for_stop)
                if str(entry_sig).startswith("BUY_"):
                    plan = sc.calc_trade_plan(df2_for_stop, entry_sig)
                    if plan and plan.get("StopPrice") is not None:
                        stop_price = float(plan["StopPrice"])
        except Exception:
            stop_price = np.nan

        tr = pd.concat([tr, pd.DataFrame([{
            "Ticker": t,
            "SignalDate": signal_date,
            "EntryDate": entry_date,
            "EntryPrice": float(entry_price),
            "StopPrice": stop_price,   # ✅ 저장
            "Status": "OPEN",
            "DaysHeld": 0,
            "LastBarDate": pd.NaT,
            "ExitDate": pd.NaT,
            "ExitPrice": np.nan,
            "ReturnPct": np.nan,
            "ExitReason": ""
        }])], ignore_index=True)


    # 2) OPEN 포지션 업데이트 & 종료 판단
    if tr.empty:
        save_tracker(tr)
        return tr, pd.DataFrame()

    open_mask = (tr["Status"] == "OPEN")
    open_df = tr[open_mask].copy()

    closed_today = []

    for idx, row in open_df.iterrows():
        t = row["Ticker"]
        entry_price = float(row["EntryPrice"]) if pd.notna(row["EntryPrice"]) else None
        if entry_price is None or entry_price <= 0:
            continue

        cur_close, cur_date = _current_close(t)
        if cur_close is None or cur_date is None:
            continue

        # ✅ DaysHeld는 "새 일봉(마지막 봉 날짜)이 바뀐 경우에만" +1
        prev_last_bar = row.get("LastBarDate", None)
        prev_last_bar = _ensure_dt(prev_last_bar)

        base = int(row.get("DaysHeld", 0) or 0)

        if prev_last_bar is None:
            # 첫 업데이트: 오늘 봉을 "반영했다"로만 기록 (DaysHeld는 1로 시작하고 싶으면 +1로 바꿔도 됨)
            days_held = base if base > 0 else 1
        else:
            # 날짜가 없으면 최초 실행으로 간주
            if pd.isna(prev_last_bar):
                prev_last_bar = cur_date - timedelta(days=1)

            if cur_date > prev_last_bar:
                days_held = base + 1
            else:
                days_held = base

        tr.loc[idx, "LastBarDate"] = cur_date


        # 수익률
        ret_pct = (cur_close / entry_price - 1) * 100.0

        # === Exit 조건 ===
        exit_reason = None
        # ✅ [안정화] 진입 당일(또는 첫 반영일)에는 추세/익절 시그널로 즉시 종료하지 않음
        # - 오늘 새로 편입된 종목이 “바로 사라지는” 현상 방지
        allow_signal_exit = (days_held >= 2)

        # (A) 15거래일(근사) 도달
        if days_held >= max_hold_days:
            exit_reason = "TIME_EXIT(15D)"

        # (B) 손절: scanner의 BUY 플랜 StopPrice가 있으면 그 기준 사용
        # - TOP PICK3 BUY는 df_all row에 StopPrice가 있을 수도 있지만,
        #   tracker는 독립적으로 돌아야 하니 calc_trade_plan로 재계산해서 Stop을 얻음
        # (B) 손절: 저장된 StopPrice 우선 사용
        saved_stop = row.get("StopPrice", np.nan)
        if saved_stop is not None and np.isfinite(float(saved_stop)):
            if cur_close < float(saved_stop):
                exit_reason = f"STOP_LOSS(<{float(saved_stop):.2f})"
        else:
            # ✅ fallback: StopPrice가 저장 안된 과거 데이터만 재계산
            try:
                stop_price = row.get("StopPrice", np.nan)
                stop_price = float(stop_price) if pd.notna(stop_price) else None
                if stop_price is not None and cur_close < stop_price:
                    exit_reason = f"STOP_LOSS(<{stop_price:.2f})"
            except Exception:
                pass


        # (C) 매도/익절 시그널: holding_risk_review 기반
        if exit_reason is None and allow_signal_exit:
            action, _ = _exit_signal_from_scanner(t, shares=1.0, avg_price=entry_price)
            if action in ("SELL_TRAIL", "SELL_TREND", "TAKE_PROFIT"):
                exit_reason = action


        # 업데이트 반영
        tr.loc[idx, "DaysHeld"] = days_held

        if exit_reason is not None:
            tr.loc[idx, "Status"] = "CLOSED"
            tr.loc[idx, "ExitDate"] = cur_date
            tr.loc[idx, "ExitPrice"] = float(cur_close)
            tr.loc[idx, "ReturnPct"] = float(ret_pct)
            tr.loc[idx, "ExitReason"] = exit_reason
            closed_today.append(tr.loc[idx].to_dict())

    save_tracker(tr)

    closed_df = pd.DataFrame(closed_today) if closed_today else pd.DataFrame()
    return tr, closed_df

def compute_cum_returns(tr: pd.DataFrame, today: datetime.date):
    """
    ✅ 방어형 누적 수익률 계산
    - CLOSED 행 기준 ReturnPct 합산
    - 오래된 CSV/깨진 CSV로 인해 컬럼이 없을 때도 0으로 안전 처리
    """
    if tr is None or not isinstance(tr, pd.DataFrame) or tr.empty:
        return {"daily": 0.0, "monthly": 0.0, "yearly": 0.0, "total": 0.0}

    # ✅ 컬럼 방어(없으면 생성)
    if "Status" not in tr.columns:
        return {"daily": 0.0, "monthly": 0.0, "yearly": 0.0, "total": 0.0}
    if "ExitDate" not in tr.columns:
        tr = tr.copy()
        tr["ExitDate"] = pd.NaT
    if "ReturnPct" not in tr.columns:
        tr = tr.copy()
        tr["ReturnPct"] = 0.0

    c = tr[tr["Status"] == "CLOSED"].copy()
    if c.empty:
        return {"daily": 0.0, "monthly": 0.0, "yearly": 0.0, "total": 0.0}

    # 타입 정리
    c["ExitDate"] = pd.to_datetime(c["ExitDate"], errors="coerce").dt.date
    c["ReturnPct"] = pd.to_numeric(c["ReturnPct"], errors="coerce").fillna(0.0)

    def _sum_in(days: int) -> float:
        cutoff = today - timedelta(days=days)

        # ExitDate가 None/NaT면 제외
        mask = c["ExitDate"].apply(lambda d: (d is not None) and (d >= cutoff))
        # ✅ 혹시라도 ReturnPct가 또 없으면 0
        if "ReturnPct" not in c.columns:
            return 0.0
        return float(c.loc[mask, "ReturnPct"].sum())

    daily = _sum_in(1)
    monthly = _sum_in(30)
    yearly = _sum_in(365)
    total = float(c["ReturnPct"].sum()) if "ReturnPct" in c.columns else 0.0

    return {"daily": daily, "monthly": monthly, "yearly": yearly, "total": total}

def compute_open_avg_return(tr: pd.DataFrame) -> float:
    """
    ✅ OPEN(표에 있는) 종목들의 '현재 Return%' 평균
    - EntryPrice(PrevClose) 대비 현재 종가 기준
    - 데이터 못 가져오는 종목은 제외
    """
    if tr is None or not isinstance(tr, pd.DataFrame) or tr.empty:
        return 0.0

    # 컬럼 방어
    if "Status" not in tr.columns or "Ticker" not in tr.columns or "EntryPrice" not in tr.columns:
        return 0.0

    open_df = tr[tr["Status"] == "OPEN"].copy()
    if open_df.empty:
        return 0.0

    rets = []
    for _, r in open_df.iterrows():
        t = str(r.get("Ticker", "")).upper().strip()
        entry = r.get("EntryPrice", None)

        try:
            if not t or entry is None or not np.isfinite(float(entry)) or float(entry) <= 0:
                continue
        except Exception:
            continue

        cur_close, _ = _current_close(t)
        if cur_close is None:
            continue

        ret = (float(cur_close) / float(entry) - 1) * 100.0
        rets.append(ret)

    if not rets:
        return 0.0

    return float(np.mean(rets))


def _bar10(pct_0_100: float):
    v = 0 if pct_0_100 is None else float(pct_0_100)
    v = max(0.0, min(100.0, v))
    blocks = int(round(v / 10))
    return "█" * blocks + "░" * (10 - blocks)

def risk_meter_text(rsi: float | None, atrp: float | None):
    # RSI 상태
    if rsi is None or not np.isfinite(rsi):
        rsi_line = "RSI " + _bar10(0) + " ⚪ N/A"
    else:
        if rsi < 40:
            tag = "🟠 Cold"
        elif rsi < 70:
            tag = "🟢 Healthy"
        elif rsi < 80:
            tag = "🟡 Hot"
        else:
            tag = "🔴 Overheat"
        rsi_line = f"RSI {_bar10(rsi)} {tag} ({rsi:.1f})"

    # ATR% 상태 (너 기존 출력 톤 유지: 낮으면 🟠 Low)
    if atrp is None or not np.isfinite(atrp):
        atr_line = "ATR% " + _bar10(0) + " ⚪ N/A"
    else:
        # atr%는 보통 0~10 안쪽이 많으니 보기 좋게 0~10 => 0~100으로 스케일
        atr_scaled = max(0.0, min(100.0, atrp * 10))
        if atrp < 2:
            tag = "🟠 Low"
        elif atrp < 6:
            tag = "🟢 Normal"
        else:
            tag = "🔴 High"
        atr_line = f"ATR% {_bar10(atr_scaled)} {tag} ({atrp:.2f})"

    return rsi_line, atr_line

def _round_up_to_step(x: float, step: float) -> float:
    if step <= 0:
        return x
    return math.ceil(x / step) * step

def _tp_step_by_price(price: float) -> float:
    if price >= 500:
        return 50
    if price >= 200:
        return 25
    if price >= 100:
        return 10
    if price >= 50:
        return 5
    return 1

def compute_tp_levels_from_df2(df2: pd.DataFrame, boost: bool = False):
    """
    scanner.py build_partial_tp_plan()과 같은 로직을 숫자(t1/t2/t3)로 반환
    반환: (t1, t2, t3, close) 또는 (None, None, None, close)
    """
    if df2 is None or df2.empty:
        return None, None, None, None

    last = df2.iloc[-1]
    close = float(last["Close"]) if "Close" in last else None
    atr14 = float(last["ATR14"]) if "ATR14" in last else None
    if close is None or atr14 is None or (not np.isfinite(close)) or (not np.isfinite(atr14)) or atr14 <= 0 or close <= 0:
        return None, None, None, close

    step = _tp_step_by_price(close)

    # cfg 설정값(없으면 기본)
    base_m1 = float(getattr(cfg, "TP_ATR_M1", 1.0))
    base_m2 = float(getattr(cfg, "TP_ATR_M2", 2.0))
    base_m3 = float(getattr(cfg, "TP_ATR_M3", 3.0))

    boost_m1 = float(getattr(cfg, "TP_ATR_BOOST_M1", 1.3))
    boost_m2 = float(getattr(cfg, "TP_ATR_BOOST_M2", 2.6))
    boost_m3 = float(getattr(cfg, "TP_ATR_BOOST_M3", 4.0))

    if boost:
        m1, m2, m3 = boost_m1, boost_m2, boost_m3
    else:
        m1, m2, m3 = base_m1, base_m2, base_m3

    # ATR 목표가(원값)
    t1_raw = close + atr14 * m1
    t2_raw = close + atr14 * m2
    t3_raw = close + atr14 * m3

    # High60 캡 + ATR 바닥(최소 보장) — scanner.py와 동일 컨셉
    use_cap = bool(getattr(cfg, "TP_USE_HIGH60_CAP", True))

    high60 = np.nan
    try:
        if "High" in df2.columns and len(df2) >= 60:
            high60 = float(df2["High"].tail(60).max())
    except Exception:
        high60 = np.nan

    floor_m2 = float(getattr(cfg, "TP_FLOOR_ATR_M2", 3.0))
    floor_m3 = float(getattr(cfg, "TP_FLOOR_ATR_M3", 4.5))
    t2_floor = close + atr14 * floor_m2
    t3_floor = close + atr14 * floor_m3

    cap2_mult = float(getattr(cfg, "TP_CAP_H60_MULT_2", 1.02))
    cap3_mult = float(getattr(cfg, "TP_CAP_H60_MULT_3", 1.05))

    if use_cap and np.isfinite(high60) and high60 > 0:
        if bool(getattr(cfg, "TP_CAP_DISABLE_ON_BREAKOUT", True)):
            buf = float(getattr(cfg, "TP_CAP_DISABLE_BUFFER", 0.002))
            if close >= high60 * (1 + buf):
                use_cap = False

        if use_cap:
            cap2 = high60 * cap2_mult
            cap3 = high60 * cap3_mult
            t2_raw = min(t2_raw, cap2)
            t3_raw = min(t3_raw, cap3)

    t2_raw = max(t2_raw, t2_floor)
    t3_raw = max(t3_raw, t3_floor)

    # 라운딩 + 단조 증가 보장
    t1 = _round_up_to_step(t1_raw, step)
    t2 = _round_up_to_step(t2_raw, step)
    t3 = _round_up_to_step(t3_raw, step)

    if t2 <= t1:
        t2 = t1 + step
    if t3 <= t2:
        t3 = t2 + step

    return float(t1), float(t2), float(t3), float(close)


def pick_top3(df_all: pd.DataFrame, buy_df: pd.DataFrame | None = None, watch_df: pd.DataFrame | None = None, n: int = 3):
    """
    scanner.py 정렬/우선순위와 최대한 동일하게 TOP3 선정:
      - Entry 우선순위(P) 먼저
      - 그 다음 RR > Score > 유동성
    """
    def _safe_num(x, default=np.nan):
        try:
            return float(x)
        except Exception:
            return default

    df_all = df_all.copy() if isinstance(df_all, pd.DataFrame) else pd.DataFrame()
    if df_all.empty:
        return pd.DataFrame()

    priority = {
        "BUY_BREAKOUT": 0,
        "BUY_PULLBACK": 1,
        "BUY_SMART": 2,
        "WATCH_BREAKOUT": 3,
        "WATCH_PULLBACK": 4,
        "CANDIDATE_BUY": 5,
        "SKIP": 9,
    }

    # TOP3 풀: df_all 전체에서 "우선순위 정렬" 후 상위 n개
    pool = df_all.copy()
    pool["P"] = pool["Entry"].map(priority).fillna(9).astype(int)

    # 정렬키 준비
    for col in ["RR", "Score", "Avg$Vol"]:
        if col not in pool.columns:
            pool[col] = np.nan

    pool["RR_num"] = pool["RR"].apply(_safe_num).fillna(-1.0)
    pool["Score_num"] = pool["Score"].apply(_safe_num).fillna(-1.0)
    pool["Vol_num"] = pool["Avg$Vol"].apply(_safe_num).fillna(-1.0)

    pool = pool.sort_values(
        ["P", "RR_num", "Score_num", "Vol_num"],
        ascending=[True, False, False, False]
    )

    # 중복 티커 방지 + 상위 n개
    picks = []
    used = set()
    for _, r in pool.iterrows():
        t = str(r.get("Ticker", "")).upper().strip()
        if not t or t in used:
            continue
        picks.append(r)
        used.add(t)
        if len(picks) >= n:
            break

    return pd.DataFrame(picks).reset_index(drop=True) if picks else pd.DataFrame()


def render_ticker_card(row: pd.Series, rank: int, run_date: str):
    t = row.get("Ticker", "-")
    sec = row.get("Sector", "Unknown")
    entry = row.get("Entry", "-")
    close = row.get("Close", None)
    score = row.get("Score", None)
    vol = row.get("VolRatio", None)
    rsi = row.get("RSI", None)
    atrp = row.get("ATR%", None)
    ev = row.get("EV", None)
    prob = row.get("Prob", None)


    entry_p = row.get("EntryPrice", None)
    stop_p  = row.get("StopPrice", None)
    targ_p  = row.get("TargetPrice", None)
    rr      = row.get("RR", None)
    sh      = row.get("Shares", None)
    pv      = row.get("PosValue", None)

    trig = row.get("Trigger", "")
    reasons = row.get("Reasons", "")
    note = row.get("Note", "")

    promo = row.get("PromoTag", "")
    if promo and isinstance(promo, str):
        promo_txt = f" {promo}"
    else:
        promo_txt = " 🟣✅ PROMOTED" if bool(row.get("Promoted", False)) else ""

    with st.expander(f"🧠 TICKER CARD — {t} — #{rank}  {entry}{promo_txt}", expanded=(rank == 1)):
        st.write(f"**{t}** ({sec})  | Close **{close}** | EV **{ev}** | Prob **{prob}** | Score **{score}**")
        st.write(f"Vol **{vol}x** | RSI **{rsi}** | ATR% **{atrp}**")

        if pd.notna(entry_p) and pd.notna(stop_p) and pd.notna(targ_p):
            st.write(f"Entry **{entry_p}** | Stop **{stop_p}** | Target **{targ_p}** | RR **{rr}**")
            if pd.notna(sh) and pd.notna(pv):
                st.write(f"Size **{int(sh)} sh** (~${pv})")
        else:
            st.write("Entry/Stop/Target: - (WATCH 또는 플랜 없음)")

        rsi_line, atr_line = risk_meter_text(
            float(rsi) if pd.notna(rsi) else None,
            float(atrp) if pd.notna(atrp) else None
        )
        st.code(rsi_line + "\n" + atr_line)

        if trig: st.write(f"Trigger: {trig}")
        if reasons: st.write(f"Reasons: {reasons}")
        if note: st.write(f"Note: {note}")


def build_df2(df: pd.DataFrame):
    # scanner.py에서 쓰는 지표 세팅과 동일
    close = df["Close"]
    df["SMA20"] = sc.sma(close, 20)
    df["SMA50"] = sc.sma(close, 50)
    df["SMA200"] = sc.sma(close, 200)
    df["ATR14"] = sc.atr(df, 14)
    df["MACD_H"] = sc.macd_hist(close)
    df["RSI14"] = sc.rsi(close, 14)
    df2 = df.dropna().copy()
    return df2

def update_top3_buy_tracker(top3: pd.DataFrame, run_date: str, cache_buster: str):
    """
    - TOP3 중 BUY 신호(BUY_* 또는 BUY_SMART)만 tracker에 등록
    - tracker는 st.session_state["tp3_tracker"]에 누적 저장
    - 오늘 신호도 즉시 포함되게 run_date를 그대로 StartDate로 기록
    """
    if top3 is None or not isinstance(top3, pd.DataFrame) or top3.empty:
        return

    # 세션에 tracker 없으면 생성
    if "tp3_tracker" not in st.session_state or not isinstance(st.session_state["tp3_tracker"], pd.DataFrame):
        st.session_state["tp3_tracker"] = pd.DataFrame(
            columns=["Ticker", "StartDate", "EntryType", "AvgPrice", "StartClose"]
        )

    tracker = st.session_state["tp3_tracker"].copy()

    # BUY 신호 필터
    def _is_buy(entry: str) -> bool:
        e = str(entry)
        return e in ("BUY_BREAKOUT", "BUY_PULLBACK")

    buy_rows = top3[top3["Entry"].apply(_is_buy)].copy() if "Entry" in top3.columns else pd.DataFrame()
    if buy_rows.empty:
        st.session_state["tp3_tracker"] = tracker
        return

    # 오늘도 즉시 포함되게: start close/avgprice 계산
    for _, r in buy_rows.iterrows():
        t = str(r.get("Ticker", "")).upper().strip()
        if not t:
            continue

        # 이미 추적중이면 skip
        if not tracker.empty and t in tracker["Ticker"].astype(str).str.upper().values:
            continue

        # "매수 신호 다음날"이 아니라, **오늘 신호가 뜬 날** 기준으로
        # AvgPrice는 “전일 종가”가 규칙이라 했으니, 전일 종가를 가져온다.
        df = fetch_price(t, cfg.LOOKBACK_DAYS, cache_buster)
        if df is None or df.empty or len(df) < 2:
            continue

        prev_close = float(df["Close"].iloc[-2])  # 전일 종가
        last_close = float(df["Close"].iloc[-1])  # 오늘 종가

        tracker = pd.concat([tracker, pd.DataFrame([{
            "Ticker": t,
            "StartDate": run_date,
            "EntryType": r.get("Entry", ""),
            "AvgPrice": prev_close,
            "StartClose": last_close,
        }])], ignore_index=True)

    st.session_state["tp3_tracker"] = tracker



def load_scan_snapshot_only(snapshot_path: str | None = None) -> dict:
    """
    ✅ scanner.py 결과와 100% 동일:
    - app.py에서 재계산 금지
    - scan_snapshot_YYYY-MM-DD.json만 로드해서 사용
    """
    if snapshot_path is None:
        snapshot_path = get_latest_snapshot()

    if not snapshot_path or not os.path.exists(snapshot_path):
        return {
            "error": "snapshot_not_found",
            "snapshot_path": snapshot_path,
        }

    snap = load_scan_snapshot(snapshot_path)
    snap["snapshot_path"] = snapshot_path
    # ✅ run_date가 없으면 파일명에서 만든다
    if "run_date" not in snap or not snap.get("run_date"):
        snap["run_date"] = os.path.basename(snapshot_path).replace("scan_snapshot_", "").replace(".json", "")
    return snap



def analyze_ticker_reco(ticker: str, shares: float = 1.0, avg_price: float | None = None):
    """
    ✅ 티커 분석(첫 클릭부터 안정):
    - yfinance가 첫 호출에 데이터가 짧게 내려오는/빈 값이 오는 케이스 방어
    - SMA200 포함하려면 최소 260봉 이상 필요(네 기준 유지)
    - fetch_price(min_rows=260, retries=2) 사용 + 부족 시 lookback을 단계적으로 확대 재시도
    """
    ticker = str(ticker).upper().strip()

    # 1) 기본 lookback (네가 쓰던 정책 유지)
    lookback = int(max(getattr(cfg, "LOOKBACK_DAYS", 240), 520))

    # 2) 1차 fetch (기본)
    df = fetch_price(ticker, lookback, APP_VERSION, min_rows=260, retries=2)

    # 3) 2차/3차 보강 fetch (첫 클릭 짧게 내려오는 케이스 방어)
    #    - drop_today_bar로 마지막 봉이 하나 빠져도 260은 확보해야 함
    if df is None or df.empty or len(df) < 260:
        df = fetch_price(ticker, 900, APP_VERSION, min_rows=260, retries=2)

    if df is None or df.empty or len(df) < 260:
        df = fetch_price(ticker, 1400, APP_VERSION, min_rows=260, retries=2)

    # 4) 최종 방어
    if df is None or df.empty:
        return {"error": "yfinance 데이터가 없습니다. 티커를 확인하세요."}

    if len(df) < 260:
        return {"error": f"데이터 길이 부족(최소 260봉 필요: SMA200 포함) 현재={len(df)}"}

    # 5) 지표 계산
    df2 = build_df2(df)
    if df2 is None or df2.empty or len(df2) < 140:
        return {"error": f"지표 계산 후 유효 데이터 부족(SMA200/ATR 계산 후 남은 봉이 적음) 현재={0 if df2 is None else len(df2)}"}

    last_close = float(df2.iloc[-1]["Close"])
    use_avg = float(avg_price) if (avg_price is not None and avg_price > 0) else last_close

    # 1) 매도/익절/보유(보유관리)
    risk = sc.holding_risk_review(df2, ticker, shares, use_avg)

    # 2) 추가매수(진입 신호가 다시 뜨는가 + RR/사이징 통과)
    entry, trigger, entry_hint, invalid, note = sc.decide_entry(df2)

    add_ok = False
    plan = None
    if str(entry).startswith("BUY_"):
        plan = sc.calc_trade_plan(df2, entry)
        if plan is not None and plan.get("RR", 0) >= cfg.MIN_RR and plan.get("Shares", 0) > 0:
            add_ok = True
        else:
            entry = "SKIP"
            plan = None

    # 3) 최종 추천
    if risk.get("Action") in ("SELL_TRAIL", "SELL_TREND"):
        reco = "SELL"
        why = risk.get("Reason", "")
    elif risk.get("Action") == "TAKE_PROFIT":
        reco = "SELL(부분/익절)"
        why = risk.get("Reason", "")
    elif add_ok:
        reco = "ADD_BUY"
        why = f"{trigger} | RR {plan['RR']} | Inval: {invalid}"
    else:
        reco = "HOLD"
        why = f"{risk.get('Reason','')} | 추가매수 신호 없음"

    # ✅ 목표가(ATR) 계산: ADD_BUY면 목표가 상향(boost=True)
    t1, t2, t3, cur_close = compute_tp_levels_from_df2(df2, boost=(reco == "ADD_BUY"))

    return {
        "ticker": ticker,
        "reco": reco,
        "why": why,
        "close": risk.get("Close"),
        "sell_signal": risk.get("Action"),
        "add_signal": entry,
        "plan": plan,
        "risk": risk,
        "tp": {"t1": t1, "t2": t2, "t3": t3, "close": cur_close},
        "df_tail": df2.tail(30).copy()
    }



def load_positions(path="positions.csv"):
    if not st.session_state.get("positions_df_loaded"):
        pass
    if not os.path.exists(path):
        return pd.DataFrame(columns=["Ticker", "Shares", "AvgPrice"])
    df = pd.read_csv(path)
    for c in ["Ticker", "Shares", "AvgPrice"]:
        if c not in df.columns:
            return pd.DataFrame(columns=["Ticker", "Shares", "AvgPrice"])
    df["Ticker"] = df["Ticker"].astype(str).str.upper().str.strip()
    df["Shares"] = pd.to_numeric(df["Shares"], errors="coerce")
    df["AvgPrice"] = pd.to_numeric(df["AvgPrice"], errors="coerce")
    df = df.dropna(subset=["Ticker", "Shares", "AvgPrice"])
    return df


def save_positions(df: pd.DataFrame, path="positions.csv"):
    df = df.copy()
    df["Ticker"] = df["Ticker"].astype(str).str.upper().str.strip()
    df["Shares"] = pd.to_numeric(df["Shares"], errors="coerce")
    df["AvgPrice"] = pd.to_numeric(df["AvgPrice"], errors="coerce")
    df = df.dropna(subset=["Ticker", "Shares", "AvgPrice"])
    df = df[df["Ticker"] != ""]
    df = df[["Ticker", "Shares", "AvgPrice"]]
    df.to_csv(path, index=False, encoding="utf-8-sig")


def add_or_merge(df: pd.DataFrame, ticker: str, shares: float, avg_price: float, mode="merge"):
    t = ticker.upper().strip()
    if t == "" or shares <= 0 or avg_price <= 0:
        raise ValueError("Ticker/Shares/AvgPrice 값을 확인하세요.")

    if df.empty:
        return pd.DataFrame([{"Ticker": t, "Shares": shares, "AvgPrice": avg_price}])

    if t in df["Ticker"].values:
        i = df.index[df["Ticker"] == t][0]
        if mode == "replace":
            df.at[i, "Shares"] = shares
            df.at[i, "AvgPrice"] = avg_price
        else:
            old_sh = float(df.at[i, "Shares"])
            old_ap = float(df.at[i, "AvgPrice"])
            tot = old_sh + shares
            wavg = (old_sh * old_ap + shares * avg_price) / tot
            df.at[i, "Shares"] = tot
            df.at[i, "AvgPrice"] = round(wavg, 6)
        return df

    return pd.concat([df, pd.DataFrame([{"Ticker": t, "Shares": shares, "AvgPrice": avg_price}])], ignore_index=True)


def remove_ticker(df: pd.DataFrame, ticker: str):
    t = ticker.upper().strip()
    return df[df["Ticker"] != t].copy()

def convert_recommend_action(rec: dict) -> str:
    if rec is None:
        return ""

    action = rec.get("Reco")
    why = str(rec.get("Why",""))

    # 1차 / 2차 / 3차 목표
    if "1차" in why and "익절" in why:
        return "부분 매도(1차 목표 수익률 달성!)"
    if "2차" in why and "익절" in why:
        return "부분 매도(2차 목표 수익률 달성!)"
    if "3차" in why and "익절" in why:
        return "전량 매도(3차 목표 수익률 달성!)"

    if action == "ADD_BUY":
        return "추가매수 + 목표가 상향"

    if action == "SELL":
        return "매도(하락 추세 전환)"

    return "보유"
def run_scanner_subprocess(timeout_sec: int = 900):
    """
    Windows/Streamlit에서 안 멈추게:
    - Popen으로 실행
    - stdin 차단(=input() 대기 방지)
    - timeout 지나면 terminate -> kill
    - stdout/stderr는 너무 길면 뒤쪽만 반환
    """
    scanner_path = os.path.join(BASE_DIR, "scanner.py")
    if not os.path.exists(scanner_path):
        return False, f"scanner.py not found: {scanner_path}", "", ""

    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"  # 출력 버퍼링 최소화

    try:
        try:
            r = subprocess.run(
                [sys.executable, "-u", scanner_path, "--mode", "scan"],
                cwd=BASE_DIR,
                stdin=subprocess.DEVNULL,      # input() 대기 방지
                capture_output=True,
                text=True,
                env=env,
                timeout=timeout_sec,
            )
            ok = (r.returncode == 0)
            return ok, f"returncode={r.returncode}", (r.stdout or ""), (r.stderr or "")


        except subprocess.TimeoutExpired as e:
            out = getattr(e, "stdout", "") or ""
            err = getattr(e, "stderr", "") or ""
            return False, f"TIMEOUT: {timeout_sec}s", out, err


    except Exception as e:
        return False, f"EXCEPTION: {e}", "", ""

def invalidate_snapshot_cache():
    # Streamlit 쪽 snapshot/캐시 무효화
    st.session_state.pop("scan_snap", None)
    try:
        st.cache_data.clear()
    except Exception:
        pass


# ---------- UI ----------
st.set_page_config(page_title="US Swing Scanner UI", layout="wide")
st.title("US Swing Scanner — Streamlit UI")
with st.sidebar:
    st.markdown(f"### ⚙️ App Controls\n- Version: `{APP_VERSION}`")

    colx, coly = st.columns(2)
    with colx:
        if st.button("🧹 캐시 초기화"):
            st.cache_data.clear()
            st.success("cache cleared")

    with coly:
        if st.button("🔄 강제 새로고침"):
            hard_refresh()

    st.divider()

tab1, tab2, tab3 = st.tabs(["🔎 티커 검색 (ADD/SELL/HOLD)", "📁 포트폴리오 편집 (positions.csv)", "🚀 스캔 실행 (BUY/WATCH/SELL)"])

with tab1:
    # =========================
    # 1) 티커 검색바 (최상단)
    # =========================
    st.subheader("티커 검색")
    ticker = st.text_input("Ticker", value="AAPL", help="티커만 입력해서 조회")

    if st.button("분석하기", type="primary"):
        # 기존 analyze는 shares/avg_price가 필요했지만,
        # 너 요구사항대로 ticker만 쓰도록 기본값으로 호출
        res = analyze_ticker_reco(ticker, shares=1.0, avg_price=None)
        if "error" in res:
            st.error(res["error"])
        else:
            st.success(f"[{res['ticker']}] 추천: {res['reco']}")
            st.write(res["why"])
            if res["plan"]:
                st.markdown("**Plan**")
                st.write(res["plan"])
            st.markdown("**최근 30봉 데이터(지표 포함)**")
            st.dataframe(res["df_tail"], use_container_width=True)

    st.divider()

    # =========================
    # 2) 차트 3개: SPY / QQQ / USDKRW(환율)
    # =========================
    st.markdown("## 📈 시장 차트 (최근 3개월 · 라인 + 이동평균)")
    c1, c2, c3 = st.columns(3)

    with c1:
        spy_df = fetch_price("SPY", 400, APP_VERSION)
        plot_candles(
            spy_df,
            "SPY (3M Line)",
            chart_key="mkt_spy",   # ✅ 고정 key
            months=3,
            kind="line",
            show_ma=False,         # ✅ MA 제거
        )

    with c2:
            qqq_df = fetch_price("QQQ", 400, APP_VERSION)
            plot_candles(
            qqq_df,
            "QQQ (3M Line)",
            chart_key="mkt_qqq",   # ✅ 고정 key
            months=3,
            kind="line",
            show_ma=False,
        )

    with c3:
        fx_df = _get_usdkrw_df(lookback_days=900)
        plot_candles(
            fx_df,
            "USD/KRW (3M Line)",
            chart_key="mkt_usdkrw", # ✅ 고정 key
            months=3,
            kind="line",
            show_ma=False,
        )

    st.divider()

    # =========================
    # 3) TOP PICK3 BUY 성과 트래커
    # =========================
    st.markdown("## 🧾 TOP PICK3 중 BUY 신호 성과 추적 (최대 15거래일)")

    # (선택) 디버그 ON/OFF 스위치
    DEBUG_SNAP = False

    # --- TOP PICK3 tracker용 snapshot 확보 ---
    snap = st.session_state.get("scan_snap")

    if not isinstance(snap, dict):
        snap = load_scan_snapshot_only()
        st.session_state["scan_snap"] = snap

    if DEBUG_SNAP:
        st.write("SNAPSHOT KEYS:", list(snap.keys()))

    if "error" in snap:
        st.error(f"스냅샷 에러: {snap.get('error')} | path={snap.get('snapshot_path')}")
        st.stop()

    # --- snapshot에서 데이터 꺼내기 (항상 DataFrame으로 확정) ---
    def _df(x):
        return x if isinstance(x, pd.DataFrame) else pd.DataFrame(x)

    top3 = _df(snap.get("top_picks"))

    # --- TOP PICK3 중 BUY만 ---
    if top3.empty:
        st.info("TOP PICK3 후보가 없습니다.")
    else:
        if "Entry" not in top3.columns:
            st.warning("top_picks에 'Entry' 컬럼이 없습니다. 스냅샷 포맷을 확인하세요.")
            if DEBUG_SNAP:
                st.dataframe(top3, use_container_width=True)
            st.stop()

        top3_buy = top3[top3["Entry"].astype(str).isin(["BUY_BREAKOUT", "BUY_PULLBACK", "BUY_SMART"])].copy()
        top3_buy_tickers = top3_buy["Ticker"].astype(str).str.upper().tolist() if "Ticker" in top3_buy.columns else []

        tr_all, closed_today = update_tracker_with_today(top3_buy_tickers, max_hold_days=15)

        today = datetime.utcnow().date()
        cum = compute_cum_returns(tr_all, today=today)
        open_avg = compute_open_avg_return(tr_all)

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("일간 수익률(OPEN 평균)", f"{open_avg:.2f}%")
        k2.metric("월간 수익률(누적)", f"{cum['monthly']:.2f}%")
        k3.metric("연간 수익률(누적)", f"{cum['yearly']:.2f}%")
        k4.metric("총 수익률(누적)", f"{cum['total']:.2f}%")

        st.caption("※ 누적 수익률은 '표에서 나간 종목(CLOSED)의 확정 수익률(ReturnPct)을 단순 합산'합니다.")

        open_df = tr_all[tr_all["Status"] == "OPEN"].copy()
        if open_df.empty:
            st.info("현재 추적 중인 TOP PICK3 BUY 종목이 없습니다.")
        else:
            rows = []
            for _, r in open_df.iterrows():
                t = r["Ticker"]
                entry = float(r["EntryPrice"])
                cur_close, _ = _current_close(t)
                if cur_close is None:
                    continue
                ret = (cur_close / entry - 1) * 100.0
                rows.append({
                    "Ticker": t,
                    "SignalDate": r.get("SignalDate"),
                    "EntryDate": r.get("EntryDate"),
                    "EntryPrice(PrevClose)": round(entry, 2),
                    "Close(Now)": round(float(cur_close), 2),
                    "Return%": round(ret, 2),
                    "DaysHeld": int(r.get("DaysHeld", 0)),
                })
            st.dataframe(pd.DataFrame(rows), use_container_width=True)

        if closed_today is not None and not closed_today.empty:
            st.markdown("### ✅ 오늘 종료(표에서 제외)된 종목")
            show_cols = ["Ticker","ExitDate","ExitPrice","ReturnPct","ExitReason"]
            for c in show_cols:
                if c not in closed_today.columns:
                    closed_today[c] = ""
            st.dataframe(closed_today[show_cols], use_container_width=True)


# --- snapshot에서 데이터 꺼내기 (항상 DataFrame으로 확정) ---



with tab2:
    st.subheader("포트폴리오 관리 (positions.csv)")
    path = "positions.csv"
    dfp = load_positions(path)

    st.markdown("### 현재 포트폴리오")

    if dfp.empty:
        st.info("포트폴리오가 비어있습니다.")
    else:
        rows = []

        for _, r in dfp.iterrows():
            t = str(r["Ticker"]).upper()
            shares = float(r["Shares"])
            avg_price = float(r["AvgPrice"])

            try:
                rec = analyze_ticker_reco(t, shares=shares, avg_price=avg_price)

                if "error" in rec:
                    recommend_text = "데이터 부족"
                else:
                    tp = rec.get("tp", {}) or {}
                    t1 = tp.get("t1"); t2 = tp.get("t2"); t3 = tp.get("t3"); close = tp.get("close")

                    risk_action = (rec.get("risk", {}) or {}).get("Action", "")
                    base_reco = rec.get("reco", "")

                    def _fmt(x):
                        return "-" if (x is None or (not np.isfinite(float(x)))) else f"{float(x):.0f}"

                    # 1) 추세 이탈 매도는 최우선
                    if risk_action in ("SELL_TRAIL", "SELL_TREND"):
                        recommend_text = "매도(하락 추세 전환)"
                    else:
                        # 2) 목표가 달성(ATR)로 1/2/3차 정확 분리
                        if (close is not None and t3 is not None and np.isfinite(close) and np.isfinite(t3) and close >= t3):
                            recommend_text = f"전량 매도(3차 목표 달성! { _fmt(t3) })"
                        elif (close is not None and t2 is not None and np.isfinite(close) and np.isfinite(t2) and close >= t2):
                            recommend_text = f"부분매도(2차 목표 달성! { _fmt(t2) })"
                        elif (close is not None and t1 is not None and np.isfinite(close) and np.isfinite(t1) and close >= t1):
                            recommend_text = f"부분 매도(1차 목표 달성! { _fmt(t1) })"
                        else:
                            # 3) 추가매수면 목표가 상향 포함
                            if base_reco == "ADD_BUY":
                                recommend_text = f"추가매수 + 목표가 상향(1차 목표가 { _fmt(t1) })"
                            else:
                                # 4) 그 외는 보유 + 다음 목표가 표시
                                recommend_text = f"보유(1차 목표가 { _fmt(t1) })"

            except Exception:
                recommend_text = "분석 실패"

            # ✅ 현재가(종가) 가져오기: analyze_ticker_reco 결과(tp.close) 우선 사용
            cur_close = None
            try:
                tp = rec.get("tp", {}) or {}
                cur_close = tp.get("close", None)
                if cur_close is None or (not np.isfinite(float(cur_close))):
                    # fallback: yfinance로 한 번 더
                    cur_close, _ = _current_close(t)
            except Exception:
                cur_close, _ = _current_close(t)

            # ✅ 수익률 계산 (AvgPrice 기준)
            ret_pct = None
            try:
                if cur_close is not None and np.isfinite(float(cur_close)) and avg_price > 0:
                    ret_pct = (float(cur_close) / float(avg_price) - 1) * 100.0
            except Exception:
                ret_pct = None

            rows.append({
                "Ticker": t,
                "Shares": shares,
                "AvgPrice": avg_price,
                "Return%": (round(ret_pct, 2) if ret_pct is not None else np.nan),
                "Recommend": recommend_text
            })


        pf_df = pd.DataFrame(rows)
        pf_df = pf_df[["Ticker", "Shares", "AvgPrice", "Return%", "Recommend"]]
        st.dataframe(pf_df, use_container_width=True)


    st.markdown("### 추가/업데이트")
    c1, c2, c3, c4 = st.columns([1.2, 1, 1, 1.2])
    with c1:
        t_add = st.text_input("Ticker 추가", value="")
    with c2:
        sh_add = st.number_input("Shares", min_value=0.0, value=0.0, step=1.0)
    with c3:
        ap_add = st.number_input("AvgPrice", min_value=0.0, value=0.0, step=1.0)
    with c4:
        mode = st.selectbox("동일 티커 처리", ["merge(가중평단 합산)", "replace(덮어쓰기)"])

    if st.button("포트폴리오에 추가/업데이트"):
        try:
            m = "merge" if mode.startswith("merge") else "replace"
            df_new = add_or_merge(dfp.copy(), t_add, float(sh_add), float(ap_add), mode=m)
            save_positions(df_new, path)
            st.success("저장 완료! (positions.csv 업데이트됨)")
            st.cache_data.clear()
            st.rerun()
        except Exception as e:
            st.error(str(e))

    st.markdown("### 제거")
    if dfp.empty:
        st.info("positions.csv가 비어있습니다.")
    else:
        t_list = dfp["Ticker"].astype(str).str.upper().tolist()
        t_del = st.selectbox("삭제할 티커 선택", t_list)
        if st.button("선택한 티커 삭제", type="secondary"):
            df_new = remove_ticker(dfp.copy(), t_del)
            save_positions(df_new, path)
            st.success(f"{t_del} 삭제 완료!")
            st.cache_data.clear()
            st.rerun()



with tab3:
    st.subheader("🚀 스캔 실행 & 결과 (snapshot 표시 전용)")

    # 디버그 토글(평소엔 False)
    DEBUG_TAB3 = False

    # timeout 입력
    timeout_sec = st.number_input("timeout(초)", min_value=60, max_value=3600, value=900, step=30)

    # (선택) 디버그 출력
    if DEBUG_TAB3:
        st.write("CWD:", os.getcwd())
        st.write("__file__:", os.path.abspath(__file__))
        st.write("BASE_DIR:", BASE_DIR)
        st.write("SNAPSHOT FILES (BASE_DIR):", sorted(glob.glob(os.path.join(BASE_DIR, "scan_snapshot_*.json")))[-10:])
        st.write("SNAPSHOT FILES (RECURSIVE):", sorted(glob.glob(os.path.join(BASE_DIR, "**", "scan_snapshot_*.json"), recursive=True))[-10:])
        st.write("ALL JSON FILES (RECURSIVE):", sorted(glob.glob(os.path.join(BASE_DIR, "**", "*.json"), recursive=True))[-50:])

    st.caption("버튼 클릭 시 scanner.py를 별도 프로세스로 실행 → scan_snapshot_*.json 생성 → 그 파일만 로드해서 표시합니다.")

    # --- 스캔 실행 버튼 ---
    colA, colB = st.columns([1, 3])
    with colA:
        run_btn = st.button("🚀 스캔 실행", type="primary")
    with colB:
        st.write("")  # spacing

    if run_btn:
        with st.status("scanner.py 실행 중...", expanded=True) as status:
            ok, msg, out, err = run_scanner_subprocess(timeout_sec=int(timeout_sec))

            st.write(msg)

            # ✅ stderr는 무조건 보여주기 (문제 원인 거의 다 여기 뜸)
            with st.expander("stderr (always)", expanded=(not ok)):
                st.code((err or "(empty)")[-12000:])

            with st.expander("stdout", expanded=False):
                st.code((out or "(empty)")[-12000:])

            if ok:
                status.update(label="✅ scanner.py 실행 완료", state="complete")
                # 스캔 성공이면 스냅샷 캐시/세션 리프레시
                st.session_state.pop("scan_snap", None)
                st.cache_data.clear()
            else:
                status.update(label="❌ scanner.py 실행 실패/중단", state="error")

    st.divider()

    # --- 최신 스냅샷 로드해서 표시 ---
    snap = load_scan_snapshot_only()

    if "error" in snap:
        st.error(f"스냅샷 없음: {snap.get('snapshot_path')}")
        st.info("먼저 '🚀 스캔 실행' 버튼을 눌러 snapshot을 생성하세요.")
        st.stop()

    run_date = snap.get("run_date") or snap.get("date") or snap.get("asof") or snap.get("runDate")
    if not run_date:
        sp = snap.get("snapshot_path") or ""
        run_date = os.path.basename(sp).replace("scan_snapshot_", "").replace(".json", "") or str(datetime.utcnow().date())

    st.success(f"✅ Loaded snapshot: {snap.get('snapshot_path')}  (run_date: {run_date})")

    ms = snap.get("market_state", {}) or {}
    st.write("Market State:", ms)

    # 항상 DataFrame으로 강제
    def _df(x):
        return x if isinstance(x, pd.DataFrame) else pd.DataFrame(x)

    df_all   = _df(snap.get("df_all"))
    buy_df   = _df(snap.get("buy_df"))
    watch_df = _df(snap.get("watch_df"))
    risk_df  = _df(snap.get("risk_df"))
    recos_df = _df(snap.get("recos_df"))
    top3     = _df(snap.get("top_picks"))

    st.subheader("Top Picks (snapshot)")
    if top3.empty:
        st.info("TOP PICK3 후보가 없습니다.")
    else:
        st.dataframe(top3, use_container_width=True)

    st.subheader("BUY")
    st.dataframe(buy_df, use_container_width=True)

    st.subheader("WATCH")
    st.dataframe(watch_df, use_container_width=True)

    st.subheader("SELL / TAKE PROFIT 후보")
    st.dataframe(risk_df, use_container_width=True)

    st.subheader("PORTFOLIO (ADD/SELL/HOLD)")
    st.dataframe(recos_df, use_container_width=True)

    with st.expander("ALL (raw)"):
        st.dataframe(df_all, use_container_width=True)
