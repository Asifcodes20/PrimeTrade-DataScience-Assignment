
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

def main():
    # Create outputs directory if it doesn't exist
    if not os.path.exists('outputs'):
        os.makedirs('outputs')

    # Load datasets
    trades = pd.read_csv('historical_data.csv')
    fgi = pd.read_csv('fear_greed_index.csv')

    # Clean timestamps in trades
    trades['Timestamp IST'] = pd.to_datetime(trades['Timestamp IST'], format='%d-%m-%Y %H:%M', errors='coerce')
    trades['Trade Date'] = trades['Timestamp IST'].dt.date
    trades['Trade Date'] = pd.to_datetime(trades['Trade Date'])

    # Clean FGI
    fgi['date'] = pd.to_datetime(fgi['date'], errors='coerce')

    # Merge datasets
    trades_merged = pd.merge(trades, fgi[['date', 'value', 'classification']], left_on='Trade Date', right_on='date', how='left')

    # Replace 'Extreme Fear' with 'Fear' and 'Extreme Greed' with 'Greed'
    trades_merged['classification'] = trades_merged['classification'].replace({'Extreme Fear': 'Fear', 'Extreme Greed': 'Greed'})

    # --- Print Business Insights ---
    print("--- Business Insights ---")

    # Overall PnL statistics
    total_pnl = trades_merged['Closed PnL'].sum()
    avg_pnl = trades_merged['Closed PnL'].mean()
    print(f"Total PnL: {total_pnl:.2f}")
    print(f"Average PnL: {avg_pnl:.3f}")

    # Overall Win Rate
    profit_flag = np.where(trades_merged['Closed PnL'] > 0, 1, 0)
    overall_win_rate = profit_flag.mean() * 100
    print(f"Overall Win Rate: {overall_win_rate:.2f}%")

    # Insights by Classification (Fear/Greed/Neutral)
    summary_by_classification = trades_merged.groupby('classification').agg(
        Avg_PnL=('Closed PnL', 'mean'),
        Avg_Trade_Size=('Size USD', 'mean')
    ).reset_index()
    print("\nInsights by Market Sentiment Classification:")
    print(summary_by_classification)

    # Breakeven Rate
    breakeven_pct = (trades_merged['Closed PnL'] == 0).mean() * 100
    print(f"\nBreakeven Rate: {breakeven_pct:.2f}%")

    # Win Rate by Trade Side (BUY/SELL)
    buy_win_rate = (trades_merged[trades_merged['Side'] == 'BUY']['Closed PnL'] > 0).mean() * 100
    sell_win_rate = (trades_merged[trades_merged['Side'] == 'SELL']['Closed PnL'] > 0).mean() * 100
    print(f"\nBUY Win Rate: {buy_win_rate:.2f}%")
    print(f"SELL Win Rate: {sell_win_rate:.2f}%")

    # --- Generate Charts ---

    # Chart 1: Histogram of Closed PnL
    plt.figure(figsize=(10, 6))
    sns.histplot(trades_merged['Closed PnL'], bins=50, kde=True)
    plt.title('Distribution of Closed PnL')
    plt.xlabel('Closed PnL')
    plt.ylabel('Frequency')
    plt.tight_layout()
    plt.savefig('outputs/pnl_distribution.png')
    plt.close()

    # Chart 2: Average PnL by Market Sentiment
    plt.figure(figsize=(10, 6))
    sns.barplot(x='classification', y='Avg_PnL', data=summary_by_classification, palette='viridis')
    plt.title('Average PnL by Market Sentiment')
    plt.xlabel('Market Sentiment')
    plt.ylabel('Average Closed PnL')
    plt.tight_layout()
    plt.savefig('outputs/avg_pnl_by_sentiment.png')
    plt.close()

    # Chart 3: Average Trade Size by Market Sentiment
    plt.figure(figsize=(10, 6))
    sns.barplot(x='classification', y='Avg_Trade_Size', data=summary_by_classification, palette='plasma')
    plt.title('Average Trade Size by Market Sentiment')
    plt.xlabel('Market Sentiment')
    plt.ylabel('Average Trade Size (USD)')
    plt.tight_layout()
    plt.savefig('outputs/avg_trade_size_by_sentiment.png')
    plt.close()

    # Chart 4: Win Rate by Trade Side
    win_rate_by_side = pd.DataFrame({
        'Side': ['BUY', 'SELL'],
        'Win Rate (%)': [buy_win_rate, sell_win_rate]
    })
    plt.figure(figsize=(8, 5))
    sns.barplot(x='Side', y='Win Rate (%)', data=win_rate_by_side, palette='coolwarm')
    plt.title('Win Rate by Trade Side')
    plt.xlabel('Trade Side')
    plt.ylabel('Win Rate (%)')
    plt.ylim(0, 100)
    plt.tight_layout()
    plt.savefig('outputs/win_rate_by_side.png')
    plt.close()

    # Chart 5: Box Plot of Closed PnL by Market Sentiment
    plt.figure(figsize=(12, 7))
    sns.boxplot(x='classification', y='Closed PnL', data=trades_merged, palette='viridis', showfliers=False) # showfliers=False to avoid extreme outliers distorting the plot
    plt.title('Distribution of Closed PnL by Market Sentiment')
    plt.xlabel('Market Sentiment')
    plt.ylabel('Closed PnL')
    plt.tight_layout()
    plt.savefig('outputs/pnl_boxplot_by_sentiment.png')
    plt.close()

    # Chart 6: Average Closed PnL vs. Fear/Greed Index Value
    avg_pnl_by_fgi_value = trades_merged.groupby('value')['Closed PnL'].mean().reset_index()
    plt.figure(figsize=(10, 6))
    sns.lineplot(x='value', y='Closed PnL', data=avg_pnl_by_fgi_value, marker='o')
    plt.title('Average Closed PnL vs. Fear/Greed Index Value')
    plt.xlabel('Fear/Greed Index Value')
    plt.ylabel('Average Closed PnL')
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.tight_layout()
    plt.savefig('outputs/avg_pnl_vs_fgi_value.png')
    plt.close()


if __name__ == "__main__":
    main()
