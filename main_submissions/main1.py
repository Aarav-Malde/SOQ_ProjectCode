#stoploss, weighted strength (different), vote,  curently working on this one
import pandas as pd
import numpy as np
import talib as tb
import pandas_ta as ta
from statsmodels.tsa.holtwinters import Holt
from backtester import BackTester


def process_data(data):
    """
    Compute all necessary technical indicators using only past and current data.
    """
    data['SMA_20'] = data['close'].rolling(window=20).mean()
    data['SMA_50'] = data['close'].rolling(window=50).mean()

    data['EMA_12'] = data['close'].ewm(span=12, adjust=False).mean()
    data['EMA_26'] = data['close'].ewm(span=26, adjust=False).mean()
    data['EMA_CROSS'] = data['EMA_12'] - data['EMA_26']

    data['RSI_14'] = tb.RSI(data['close'], timeperiod=14)

    data['MACD'], data['MACD_signal'], data['MACD_hist'] = tb.MACD(
        data['close'], fastperiod=12, slowperiod=26, signalperiod=9
    )

    data['BB_upper'], data['BB_middle'], data['BB_lower'] = tb.BBANDS(
        data['close'], timeperiod=20, nbdevup=2, nbdevdn=2, matype=0
    )

    data['OBV'] = tb.OBV(data['close'], data['volume'])
    data['ATR'] = ta.atr(data['high'], data['low'], data['close'], length=14)

    rolling_mean = data['close'].rolling(window=20).mean()
    rolling_std = data['close'].rolling(window=20).std()
    data['z_score'] = (data['close'] - rolling_mean) / rolling_std

    holt_forecast = []
    for i in range(len(data)):
        if i < 20:
            holt_forecast.append(np.nan)
        else:
            try:
                model = Holt(data['close'].iloc[:i])
                fit = model.fit(optimized=True)
                forecast = fit.forecast(1)[0]
                holt_forecast.append(forecast)
            except:
                holt_forecast.append(np.nan)
    data['HOLT_FORECAST'] = holt_forecast

    return data


def compute_score(row, data):
    score = 0
    components = []

    weights = {
        'sma': 1.0,
        'ema': 2.0,
        'rsi': 1.0,
        'macd': 2.0,
        'bb': 1.0,
        'holt': 0.5,
        'obv': 0.5,
    }

    if row['SMA_20'] > row['SMA_50']:
        score += 1 * weights['sma']
        components.append('SMA')
    else:
        score -= 1 * weights['sma']

    if row['EMA_CROSS'] > 0:
        score += 1 * weights['ema']
        components.append('EMA')
    else:
        score -= 1

    if row['RSI_14'] < 30:
        score += 1 * weights['rsi']
        components.append('RSI')
    elif row['RSI_14'] > 70:
        score -= 1 * weights['rsi']

    if row['MACD'] > row['MACD_signal']:
        score += 1 * weights['macd']
        components.append('MACD')
    else:
        score -= 1 * weights['macd']

    if row['close'] < row['BB_lower']:
        score += 1  * weights['bb']
        components.append('BB')
    elif row['close'] > row['BB_upper']:
        score -= 1 * weights['bb']

    if row['HOLT_FORECAST'] > row['close']:
        score += 1  * weights['holt']
    else:
        score -= 1 * weights['holt']

    if data['OBV'].iloc[-1] > data['OBV'].iloc[-5]:
        score += 1 * weights['obv']
        components.append('OBV')
    else:
        score -= 1. * weights['obv']

    return score, components


def strat(data, current_position, entry_price, stop_loss_triggered):
    if len(data) < 50:
        return 0, False

    row = data.iloc[-1]
    score, components = compute_score(row, data)

    # Stop-loss logic
    if current_position != 0 and entry_price is not None:
        price_change = (row['close'] - entry_price) / entry_price
        if (current_position == 1 and price_change <= -0.05) or (current_position == -1 and price_change >= 0.05):
            print(f"STOP LOSS triggered at {row['close']}, change: {price_change:.2%}")
            return -current_position, True  # Exit position

    # Prevent re-entry unless 3+ indicators align after stop loss
    if stop_loss_triggered:
        if abs(score) >= 3:
            signal = 1 if score > 0 else -1
            return signal, False
        return 0, True

    # Normal entry/exit logic
    if abs(score) >= 2:
        signal = 1 if score > 0 else -1
    else:
        signal = 0

    # Avoid doubling down
    if (current_position == 1 and signal == 1) or (current_position == -1 and signal == -1):
        signal = 0

    return signal, stop_loss_triggered


def main():
    data = pd.read_csv("BTC_2019_2023_1d.csv")
    processed_data = process_data(data)

    signals = []
    position = 0
    entry_price = None
    stop_loss_triggered = False

    for i in range(len(processed_data)):
        current_data = processed_data.iloc[:i+1]
        if len(current_data) < 50:
            signals.append(0)
            continue

        signal, stop_loss_triggered = strat(current_data, position, entry_price, stop_loss_triggered)

        if signal != 0:
            if position == 0:
                entry_price = processed_data['close'].iloc[i]
            elif signal == -position:  # closing position
                entry_price = None

        position += signal
        position = max(min(position, 1), -1)
        signals.append(signal)

    processed_data['signals'] = signals
    processed_data.to_csv("final_data.csv", index=False)

    bt = BackTester("BTC", signal_data_path="final_data.csv", master_file_path="final_data.csv", compound_flag=1)
    bt.get_trades(1000)

    for trade in bt.trades:
        print(trade)
        print(trade.pnl())

    stats = bt.get_statistics()
    if stats is None:
        print("No statistics available. Possibly no trades were executed.")
    else:
        for key, val in stats.items():
            print(key, ":", val)

    bt.make_trade_graph()
    bt.make_pnl_graph()


if __name__ == "__main__":
    main()
