import MetaTrader5 as mt5
import pandas as pd
import numpy as np
import time
import logging
from datetime import datetime


SYMBOL            = "XAUUSDm"
TIMEFRAME         = mt5.TIMEFRAME_M15

EMA_FAST          = 11
EMA_SLOW          = 21

RISK_PERCENT      = 0.3        # Balance ka % per trade
STOP_LOSS_PIPS    = 15
TAKE_PROFIT_PIPS  = 30
SPREAD_PIPS       = 0.28       # Exness actual spread
PIP_SIZE          = 0.001   # ← Digits=3 → 1 pip = 0.001
PIP_VALUE_PER_LOT = 0.1     # ← Contract 100 XAU, adjust accordingly
MIN_LOT           = 0.01
MAX_LOT           = 5.0

# ── Backtest settings ──
BACKTEST_BALANCE  = 1000.0
BACKTEST_START = datetime(2026, 1, 1)
BACKTEST_END   = datetime(2026, 4, 1)
MARGIN_CALL_PCT   = 20.0

# ── Live settings ──
MAX_DAILY_LOSS_PCT = 5.0
MAGIC_NUMBER       = 20250101
CHECK_INTERVAL_SEC = 60
CANDLES_NEEDED     = 50


logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s | %(message)s',
    handlers=[
        # logging.FileHandler("ema_bot.log"),
        logging.StreamHandler()
    ]
)
log = logging.getLogger(__name__)


def connect_mt5():
    if not mt5.initialize():
        log.error(f"MT5 connect nahi hua: {mt5.last_error()}")
        return False
    info = mt5.account_info()
    if info is None:
        log.error("Account info nahi mili")
        return False
    mode = "DEMO" if info.trade_mode == 0 else "LIVE"
    log.info(f"MT5 Connected | {info.company} | {mode} | Balance: ${info.balance:.2f}")
    return True

def calculate_lot(balance):
    risk_amount = balance * (RISK_PERCENT / 100)
    lot = risk_amount / (STOP_LOSS_PIPS * PIP_VALUE_PER_LOT)
    lot = round(lot, 2)
    return max(MIN_LOT, min(MAX_LOT, lot))

def add_ema(df):
    df[f'EMA{EMA_FAST}'] = df['close'].ewm(span=EMA_FAST, adjust=False).mean()
    df[f'EMA{EMA_SLOW}'] = df['close'].ewm(span=EMA_SLOW, adjust=False).mean()
    df['diff']      = df[f'EMA{EMA_FAST}'] - df[f'EMA{EMA_SLOW}']
    df['prev_diff'] = df['diff'].shift(1)
    df['signal']    = 0
    df.loc[(df['prev_diff'] < 0) & (df['diff'] > 0), 'signal'] =  1
    df.loc[(df['prev_diff'] > 0) & (df['diff'] < 0), 'signal'] = -1
    return df

# ══════════════════════════════════════════════════════
#  BACKTEST MODE
# ══════════════════════════════════════════════════════
def run_backtest():
    log.info("\n" + "="*54)
    log.info("  BACKTEST MODE START")
    log.info("="*54)

    if not connect_mt5():
        return

    # ── Data fetch ──
    rates = mt5.copy_rates_range(SYMBOL, TIMEFRAME, BACKTEST_START, BACKTEST_END)
    mt5.shutdown()

    if rates is None or len(rates) == 0:
        log.error("Data nahi mila")
        return

    df = pd.DataFrame(rates)
    df['time'] = pd.to_datetime(df['time'], unit='s')
    df.set_index('time', inplace=True)
    df = add_ema(df)
    log.info(f"Total Candles: {len(df)} | {BACKTEST_START.date()} → {BACKTEST_END.date()}")
    log.info(f"BUY signals: {(df['signal']==1).sum()} | SELL signals: {(df['signal']==-1).sum()}")

    # ── Backtest engine ──
    balance       = BACKTEST_BALANCE
    peak_balance  = BACKTEST_BALANCE
    max_drawdown  = 0.0
    margin_limit  = BACKTEST_BALANCE * (MARGIN_CALL_PCT / 100)
    trades        = []
    in_trade      = False
    trade_type    = None
    entry_price   = 0.0
    entry_time    = None
    current_lot   = 0.0
    margin_called = False

    for i in range(1, len(df)):
        row   = df.iloc[i]
        price = row['close']

        if balance <= margin_limit and not margin_called:
            log.warning(f"MARGIN CALL! ${balance:.2f} | Time: {df.index[i]}")
            margin_called = True
            in_trade = False

        if margin_called:
            break

        # ── Existing trade ──
        if in_trade:
            pips_move   = 0.0
            exit_reason = None
            exit_price  = None

            if trade_type == 'BUY':
                pips_move = (price - entry_price) / PIP_SIZE
                if pips_move <= -STOP_LOSS_PIPS:
                    pips_move, exit_reason = -STOP_LOSS_PIPS, 'SL'
                    exit_price = entry_price - STOP_LOSS_PIPS * PIP_SIZE
                elif pips_move >= TAKE_PROFIT_PIPS:
                    pips_move, exit_reason = TAKE_PROFIT_PIPS, 'TP'
                    exit_price = entry_price + TAKE_PROFIT_PIPS * PIP_SIZE

            elif trade_type == 'SELL':
                pips_move = (entry_price - price) / PIP_SIZE
                if pips_move <= -STOP_LOSS_PIPS:
                    pips_move, exit_reason = -STOP_LOSS_PIPS, 'SL'
                    exit_price = entry_price + STOP_LOSS_PIPS * PIP_SIZE
                elif pips_move >= TAKE_PROFIT_PIPS:
                    pips_move, exit_reason = TAKE_PROFIT_PIPS, 'TP'
                    exit_price = entry_price - TAKE_PROFIT_PIPS * PIP_SIZE

            if not exit_reason:
                if (trade_type == 'BUY' and row['signal'] == -1) or \
                   (trade_type == 'SELL' and row['signal'] == 1):
                    exit_reason = 'Signal'
                    exit_price  = price
                    pips_move   = ((price - entry_price) if trade_type == 'BUY'
                                   else (entry_price - price)) / PIP_SIZE

            if exit_reason:
                gross_pnl   = pips_move * PIP_VALUE_PER_LOT * current_lot
                spread_cost = SPREAD_PIPS * PIP_VALUE_PER_LOT * current_lot
                net_pnl     = gross_pnl - spread_cost
                balance    += net_pnl

                if balance > peak_balance:
                    peak_balance = balance
                dd = peak_balance - balance
                if dd > max_drawdown:
                    max_drawdown = dd

                trades.append({
                    'Entry Time':  entry_time,
                    'Exit Time':   df.index[i],
                    'Type':        trade_type,
                    'Lot':         round(current_lot, 2),
                    'Entry':       round(entry_price, 3),
                    'Exit':        round(exit_price, 3),
                    'Pips':        round(pips_move, 1),
                    'Gross P&L':   round(gross_pnl, 2),
                    'Spread':      round(spread_cost, 2),
                    'Net P&L':     round(net_pnl, 2),
                    'Balance':     round(balance, 2),
                    'Reason':      exit_reason,
                    'Result':      'WIN' if net_pnl > 0 else 'LOSS',
                })
                in_trade = False

        # ── New trade ──
        if not in_trade and row['signal'] != 0 and not margin_called:
            current_lot  = calculate_lot(balance)
            spread_entry = SPREAD_PIPS * PIP_VALUE_PER_LOT * current_lot
            balance     -= spread_entry
            in_trade     = True
            trade_type   = 'BUY' if row['signal'] == 1 else 'SELL'
            entry_price  = price
            entry_time   = df.index[i]

    # ── Results ──
    if not trades:
        log.info("Koi trade nahi hua.")
        return

    tdf          = pd.DataFrame(trades)
    total        = len(tdf)
    wins         = tdf[tdf['Result'] == 'WIN']
    losses       = tdf[tdf['Result'] == 'LOSS']
    win_rate     = len(wins) / total * 100
    total_pnl    = tdf['Net P&L'].sum()
    total_spread = tdf['Spread'].sum()
    avg_win      = wins['Net P&L'].mean()   if len(wins)   > 0 else 0
    avg_loss     = losses['Net P&L'].mean() if len(losses) > 0 else 0
    pf           = abs(wins['Net P&L'].sum() / losses['Net P&L'].sum()) if len(losses) > 0 else float('inf')
    final_bal    = BACKTEST_BALANCE + total_pnl
    ret_pct      = total_pnl / BACKTEST_BALANCE * 100
    dd_pct       = max_drawdown / BACKTEST_BALANCE * 100

    results_list = tdf['Result'].tolist()
    max_cw = max_cl = cw = cl = 0
    for r in results_list:
        if r == 'WIN':
            cw += 1; cl = 0; max_cw = max(max_cw, cw)
        else:
            cl += 1; cw = 0; max_cl = max(max_cl, cl)

    print("\n" + "="*54)
    print("   BACKTEST RESULTS — EMA11×EMA21")
    print("="*54)
    print(f"  Symbol        : {SYMBOL}")
    print(f"  Timeframe     : M15")
    print(f"  Period        : {BACKTEST_START.date()} → {BACKTEST_END.date()}")
    print(f"  Risk/trade    : {RISK_PERCENT}%  |  Spread: {SPREAD_PIPS} pips")
    print(f"  SL / TP       : {STOP_LOSS_PIPS} / {TAKE_PROFIT_PIPS} pips")
    print("-"*54)
    print(f"  Initial       : ${BACKTEST_BALANCE:>10,.2f}")
    print(f"  Final         : ${final_bal:>10,.2f}")
    print(f"  Net P&L       : ${total_pnl:>10,.2f}")
    print(f"  Return        : {ret_pct:>10.2f}%")
    print(f"  Spread Cost   : ${total_spread:>10,.2f}")
    print("-"*54)
    print(f"  Total Trades  : {total}")
    print(f"  Win / Loss    : {len(wins)} / {len(losses)}")
    print(f"  Win Rate      : {win_rate:.2f}%")
    print(f"  Avg Win       : ${avg_win:>8.2f}")
    print(f"  Avg Loss      : ${avg_loss:>8.2f}")
    print(f"  Profit Factor : {pf:.2f}")
    print("-"*54)
    print(f"  Max Drawdown  : ${max_drawdown:>8.2f}  ({dd_pct:.2f}%)")
    print(f"  Max Consec W  : {max_cw}")
    print(f"  Max Consec L  : {max_cl}")
    if margin_called:
        print(f"  MARGIN CALL!  : Hua — balance ${margin_limit:.2f} se neeche gaya")
    print("="*54)

    if pf >= 1.5 and win_rate >= 40 and not margin_called:
        print("  ASSESSMENT: Profitable — live/demo test karein")
    elif pf >= 1.0 and not margin_called:
        print("  ASSESSMENT: Marginal — parameters theek karein")
    else:
        print("  ASSESSMENT: Profitable nahi — strategy badlein")

    tdf.to_csv("backtest_results.csv", index=False)
    print("  Saved: backtest_results.csv")
    print("="*54)

# ══════════════════════════════════════════════════════
#  LIVE / DEMO MODE
# ══════════════════════════════════════════════════════
def get_candles(symbol, timeframe, count=100):
    rates = mt5.copy_rates_from_pos(symbol, timeframe, 0, count)
    if rates is None:
        return None
    df = pd.DataFrame(rates)
    df['time'] = pd.to_datetime(df['time'], unit='s')
    df.set_index('time', inplace=True)
    return df

def get_signal_live():
    df = get_candles(SYMBOL, TIMEFRAME, count=100)
    if df is None or len(df) < CANDLES_NEEDED:
        return 0, 0, 0
    df = add_ema(df)
    # -1 = current open candle, -2 = last closed, -3 = one before
    prev2 = df.iloc[-3]
    prev1 = df.iloc[-2]
    prev_diff = prev2[f'EMA{EMA_FAST}'] - prev2[f'EMA{EMA_SLOW}']
    curr_diff = prev1[f'EMA{EMA_FAST}'] - prev1[f'EMA{EMA_SLOW}']
    signal = 0
    if prev_diff < 0 and curr_diff > 0:
        signal = 1
    elif prev_diff > 0 and curr_diff < 0:
        signal = -1
    return signal, prev1[f'EMA{EMA_FAST}'], prev1[f'EMA{EMA_SLOW}']

def get_open_trade():
    positions = mt5.positions_get(symbol=SYMBOL)
    if not positions:
        return None
    for p in positions:
        if p.magic == MAGIC_NUMBER:
            return p
    return None

def open_trade(direction, lot, sl, tp):
    tick     = mt5.symbol_info_tick(SYMBOL)
    sym_info = mt5.symbol_info(SYMBOL)
    if tick is None or sym_info is None:
        return False

    price      = tick.ask if direction == 'BUY' else tick.bid
    order_type = mt5.ORDER_TYPE_BUY if direction == 'BUY' else mt5.ORDER_TYPE_SELL

    # ── FIXED: Digits=3, StopLevel=0 ke liye ──
    digits  = sym_info.digits          # 3
    point   = sym_info.point           # 0.001
    spread  = tick.ask - tick.bid      # live floating spread

    # StopLevel=0 → spread * 1.5 + 20 point buffer use karo
    min_dist = spread * 1.5 + point * 20

    log.info(f"Price: {price:.3f} | Spread: {spread:.3f} | min_dist: {min_dist:.3f}")

    if direction == 'BUY':
        sl = price - max(STOP_LOSS_PIPS * PIP_SIZE, min_dist)
        tp = price + max(TAKE_PROFIT_PIPS * PIP_SIZE, min_dist)
    else:
        sl = price + max(STOP_LOSS_PIPS * PIP_SIZE, min_dist)
        tp = price - max(TAKE_PROFIT_PIPS * PIP_SIZE, min_dist)

    # Digits=3 ke liye round karo (pehle 2 tha — galat!)
    sl = round(sl, digits)
    tp = round(tp, digits)

    log.info(f"Final SL: {sl} | Final TP: {tp}")

    req = {
        "action":       mt5.TRADE_ACTION_DEAL,
        "symbol":       SYMBOL,
        "volume":       lot,
        "type":         order_type,
        "price":        price,
        "sl":           sl,
        "tp":           tp,
        "deviation":    20,
        "magic":        MAGIC_NUMBER,
        "comment":      f"EMA{EMA_FAST}x{EMA_SLOW}",
        "type_time":    mt5.ORDER_TIME_GTC,
        "type_filling": mt5.ORDER_FILLING_IOC,
    }

    result = mt5.order_send(req)
    if result.retcode != mt5.TRADE_RETCODE_DONE:
        log.error(f"Order fail: {result.retcode} | {result.comment}")
        return False

    log.info(f"TRADE OPEN | {direction} | Lot: {lot} | Price: {price:.3f} | SL: {sl} | TP: {tp} | #{result.order}")
    return True

def close_trade(pos):
    tick = mt5.symbol_info_tick(pos.symbol)
    if tick is None:
        return False
    price      = tick.bid if pos.type == mt5.ORDER_TYPE_BUY else tick.ask
    order_type = mt5.ORDER_TYPE_SELL if pos.type == mt5.ORDER_TYPE_BUY else mt5.ORDER_TYPE_BUY
    req = {
        "action":       mt5.TRADE_ACTION_DEAL,
        "symbol":       pos.symbol,
        "volume":       pos.volume,
        "type":         order_type,
        "position":     pos.ticket,
        "price":        price,
        "deviation":    20,
        "magic":        MAGIC_NUMBER,
        "comment":      "EMA Bot Close",
        "type_time":    mt5.ORDER_TIME_GTC,
        "type_filling": mt5.ORDER_FILLING_IOC,
    }
    result = mt5.order_send(req)
    if result.retcode != mt5.TRADE_RETCODE_DONE:
        log.error(f"Close fail: {result.retcode} | {result.comment}")
        return False
    log.info(f"TRADE CLOSED | #{pos.ticket} | Price: {price:.3f}")
    return True

def wait_for_new_candle():
    last_time = None
    while True:
        bars = mt5.copy_rates_from_pos(SYMBOL, TIMEFRAME, 0, 2)
        if bars is not None and len(bars) >= 2:
            t = bars[-2]['time']
            if last_time is None:
                last_time = t
            elif t != last_time:
                return
        time.sleep(CHECK_INTERVAL_SEC)

def run_live():
    log.info("\n" + "="*54)
    log.info("  LIVE / DEMO MODE START")
    log.info("="*54)

    if not connect_mt5():
        return

    info = mt5.account_info()
    mode = "DEMO" if info.trade_mode == 0 else "LIVE"

    if info.trade_mode != 0:
        log.warning("LIVE ACCOUNT! Real paisa trade hoga.")
        confirm = input("Sure hain? (yes/no): ").strip().lower()
        if confirm != "yes":
            mt5.shutdown()
            return

    day_start_balance = info.balance
    log.info(f"Mode: {mode} | Start Balance: ${day_start_balance:.2f}")

    # Symbol select
    if not mt5.symbol_info(SYMBOL).visible:
        mt5.symbol_select(SYMBOL, True)

    log.info("Bot chal raha hai... Ctrl+C se band karein\n")

    try:
        while True:
            acct    = mt5.account_info()
            balance = acct.balance

            # ── Daily loss check ──
            daily_loss_pct = (day_start_balance - balance) / day_start_balance * 100
            if daily_loss_pct >= MAX_DAILY_LOSS_PCT:
                log.warning(f"Daily loss {daily_loss_pct:.2f}% — bot band!")
                pos = get_open_trade()
                if pos:
                    close_trade(pos)
                break

            # ── Signal ──
            signal, ema_f, ema_s = get_signal_live()
            sig_str = 'BUY' if signal == 1 else 'SELL' if signal == -1 else 'NONE'
            log.info(f"Balance: ${balance:.2f} | EMA{EMA_FAST}: {ema_f:.2f} | EMA{EMA_SLOW}: {ema_s:.2f} | Signal: {sig_str}")

            pos = get_open_trade()

            # ── Opposite signal par close ──
            if pos is not None:
                is_buy  = pos.type == mt5.ORDER_TYPE_BUY
                is_sell = pos.type == mt5.ORDER_TYPE_SELL
                if (is_buy and signal == -1) or (is_sell and signal == 1):
                    log.info("Opposite signal — trade close...")
                    close_trade(pos)
                    pos = None
                    time.sleep(2)

            # ── New trade open ──
            if pos is None and signal != 0:
                lot  = calculate_lot(balance)
                tick = mt5.symbol_info_tick(SYMBOL)
                if signal == 1:
                    entry = tick.ask
                    sl    = entry - STOP_LOSS_PIPS   * PIP_SIZE
                    tp    = entry + TAKE_PROFIT_PIPS * PIP_SIZE
                    open_trade('BUY', lot, sl, tp)
                else:
                    entry = tick.bid
                    sl    = entry + STOP_LOSS_PIPS   * PIP_SIZE
                    tp    = entry - TAKE_PROFIT_PIPS * PIP_SIZE
                    open_trade('SELL', lot, sl, tp)

            log.info("Next candle ka wait...\n")
            wait_for_new_candle()

    except KeyboardInterrupt:
        log.info("Bot band (Ctrl+C)")
        pos = get_open_trade()
        if pos:
            log.info("Open trade close kar raha hoon...")
            close_trade(pos)
    finally:
        mt5.shutdown()
        log.info("MT5 Disconnected.")

# ══════════════════════════════════════════════════════
#  MAIN MENU
# ══════════════════════════════════════════════════════
def main():
    print("\n" + "="*54)
    print("   EMA 11×21 BOT — XAUUSDm M15")
    print("="*54)
    print(f"  Risk/Trade   : {RISK_PERCENT}%")
    print(f"  SL / TP      : {STOP_LOSS_PIPS} / {TAKE_PROFIT_PIPS} pips")
    print(f"  Spread       : {SPREAD_PIPS} pips")
    print(f"  Daily Stop   : {MAX_DAILY_LOSS_PCT}%")
    print("="*54)
    print("\n  1 → Backtest  (history par test karo)")
    print("  2 → Live/Demo (real-time trading shuru karo)")
    print()

    choice = input("Mode chunein (1 ya 2): ").strip()

    if choice == "1":
        run_backtest()
    elif choice == "2":
        run_live()
    else:
        print("Galat choice — 1 ya 2 dalein")

if __name__ == "__main__":
    main()