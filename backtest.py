import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import rcParams

rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
rcParams['axes.unicode_minus'] = False

COMMISSION_RATE = 0.0003
SLIPPAGE_RATE = 0.001


def load_data(filepath):
    df = pd.read_csv(filepath)
    df['Date'] = pd.to_datetime(df['Date'])
    df.sort_values('Date', inplace=True)
    df.reset_index(drop=True, inplace=True)
    return df


def calc_ma(df, periods):
    for p in periods:
        df[f'MA{p}'] = df['Close'].rolling(window=p).mean()
    return df


def generate_signals(df):
    df['Signal'] = 0
    df.loc[df['MA5'] > df['MA20'], 'Signal'] = 1
    df['ExecPosition'] = df['Signal'].shift(1).diff()
    return df


def backtest(df, initial_capital=100000):
    capital = initial_capital
    shares = 0
    portfolio_values = []
    positions = []
    total_commission = 0.0
    exec_prices = [np.nan] * len(df)

    for i in range(len(df)):
        open_price = df['Open'].iloc[i]
        close = df['Close'].iloc[i]
        exec_pos = df['ExecPosition'].iloc[i]

        if exec_pos == 1 and shares == 0:
            buy_price = open_price * (1 + SLIPPAGE_RATE)
            commission = capital * COMMISSION_RATE
            total_commission += commission
            actual_capital = capital - commission
            shares = actual_capital / buy_price
            capital = 0
            exec_prices[i] = buy_price
            positions.append(('BUY', df['Date'].iloc[i], buy_price, commission))
        elif exec_pos == -1 and shares > 0:
            sell_price = open_price * (1 - SLIPPAGE_RATE)
            sell_amount = shares * sell_price
            commission = sell_amount * COMMISSION_RATE
            total_commission += commission
            capital = sell_amount - commission
            shares = 0
            exec_prices[i] = sell_price
            positions.append(('SELL', df['Date'].iloc[i], sell_price, commission))

        portfolio_value = capital + shares * close
        portfolio_values.append(portfolio_value)

    if shares > 0:
        last_close = df['Close'].iloc[-1]
        sell_amount = shares * last_close
        commission = sell_amount * COMMISSION_RATE
        total_commission += commission
        capital = sell_amount - commission
        shares = 0
        exec_prices[-1] = last_close
        positions.append(('SELL', df['Date'].iloc[-1], last_close, commission))
        portfolio_values[-1] = capital

    df['Portfolio'] = portfolio_values
    df['ExecPrice'] = exec_prices
    df['Benchmark'] = initial_capital * (df['Close'] / df['Close'].iloc[0])

    total_return = (df['Portfolio'].iloc[-1] / initial_capital) - 1
    benchmark_return = (df['Benchmark'].iloc[-1] / initial_capital) - 1

    return df, positions, total_return, benchmark_return, total_commission


def print_results(df, positions, total_return, benchmark_return, initial_capital, total_commission):
    print("=" * 60)
    print("双均线策略回测结果")
    print("=" * 60)
    print(f"回测区间: {df['Date'].iloc[0].strftime('%Y-%m-%d')} ~ {df['Date'].iloc[-1].strftime('%Y-%m-%d')}")
    print(f"初始资金: {initial_capital:,.2f}")
    print(f"最终资产: {df['Portfolio'].iloc[-1]:,.2f}")
    print(f"策略收益率: {total_return*100:.2f}%")
    print(f"基准收益率: {benchmark_return*100:.2f}%")
    print(f"超额收益: {(total_return - benchmark_return)*100:.2f}%")
    print(f"累计手续费: {total_commission:,.2f}")
    print(f"交易次数: {len([p for p in positions if p[0]=='BUY'])}")
    print("-" * 60)
    print("交易明细:")
    for action, date, price, commission in positions:
        print(f"  {action:4s} | {date.strftime('%Y-%m-%d')} | 价格: {price:.2f} | 手续费: {commission:,.2f}")
    print("=" * 60)


def plot_results(df, initial_capital):
    fig, axes = plt.subplots(3, 1, figsize=(14, 12), gridspec_kw={'height_ratios': [3, 1, 1]})

    ax1 = axes[0]
    ax1.plot(df['Date'], df['Close'], label='收盘价', color='gray', linewidth=0.8, alpha=0.7)
    ax1.plot(df['Date'], df['MA5'], label='MA5', color='orange', linewidth=1.2)
    ax1.plot(df['Date'], df['MA20'], label='MA20', color='blue', linewidth=1.2)

    buy_mask = df['ExecPosition'] == 1
    sell_mask = df['ExecPosition'] == -1
    ax1.scatter(df.loc[buy_mask, 'Date'], df.loc[buy_mask, 'ExecPrice'], marker='^', color='red', s=120, zorder=5, label='买入信号')
    ax1.scatter(df.loc[sell_mask, 'Date'], df.loc[sell_mask, 'ExecPrice'], marker='v', color='green', s=120, zorder=5, label='卖出信号')

    ax1.set_title('股价走势与双均线策略', fontsize=14)
    ax1.legend(loc='upper left', fontsize=10)
    ax1.set_ylabel('价格')
    ax1.grid(True, alpha=0.3)

    ax2 = axes[1]
    ax2.plot(df['Date'], df['Portfolio'], label='策略资产', color='blue', linewidth=1.2)
    ax2.plot(df['Date'], df['Benchmark'], label='基准资产', color='gray', linewidth=1.0, alpha=0.8)
    ax2.set_title('策略资产净值 vs 基准', fontsize=14)
    ax2.legend(loc='upper left', fontsize=10)
    ax2.set_ylabel('资产净值')
    ax2.grid(True, alpha=0.3)

    ax3 = axes[2]
    strategy_ret = df['Portfolio'] / initial_capital - 1
    benchmark_ret = df['Benchmark'] / initial_capital - 1
    ax3.plot(df['Date'], strategy_ret * 100, label='策略收益率(%)', color='blue', linewidth=1.2)
    ax3.plot(df['Date'], benchmark_ret * 100, label='基准收益率(%)', color='gray', linewidth=1.0, alpha=0.8)
    ax3.axhline(y=0, color='black', linewidth=0.5)
    ax3.set_title('累计收益率曲线', fontsize=14)
    ax3.legend(loc='upper left', fontsize=10)
    ax3.set_ylabel('收益率 (%)')
    ax3.set_xlabel('日期')
    ax3.grid(True, alpha=0.3)

    plt.tight_layout()
    output_path = 'backtest_result.png'
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"\n图表已保存至: {output_path}")
    plt.show()


def main():
    filepath = 'sample_data.csv'
    initial_capital = 100000

    df = load_data(filepath)
    df = calc_ma(df, [5, 20])
    df = generate_signals(df)
    df, positions, total_return, benchmark_return, total_commission = backtest(df, initial_capital)
    print_results(df, positions, total_return, benchmark_return, initial_capital, total_commission)
    plot_results(df, initial_capital)


if __name__ == '__main__':
    main()