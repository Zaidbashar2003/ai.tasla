import kagglehub
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime

# Download latest version
path = kagglehub.dataset_download("varishabatool/tesla-tsla-historical-stock-prices-20102015")
print("Path to dataset files:", path)

# Load the dataset
import os
# Let's see what files are in the directory
files = os.listdir(path)
print("Files in directory:", files)

# Assuming the main file is a CSV, let's load it
# Usually it might be named like 'TSLA.csv', 'tesla_stock.csv', etc.
csv_files = [f for f in files if f.endswith('.csv')]
if csv_files:
    file_path = os.path.join(path, csv_files[0])
    df = pd.read_csv(file_path)
else:
    # If no CSV found, let's check for other file types
    print("No CSV files found. Available files:", files)
    # We'll try to load the first file that seems like data
    if files:
        file_path = os.path.join(path, files[0])
        df = pd.read_csv(file_path)
    else:
        raise FileNotFoundError("No data files found in the directory")

print("Dataset loaded successfully!")
print("Shape:", df.shape)
print("Columns:", df.columns.tolist())
print("\nFirst 5 rows:")
print(df.head())
print("\nDataset info:")
print(df.info())

# Data cleaning and preparation
print("\n" + "="*50)
print("DATA CLEANING AND PREPARATION")
print("="*50)

# Check for missing values
print("Missing values before cleaning:")
print(df.isnull().sum())

# Handle missing values
for col in df.columns:
    if df[col].isnull().sum() > 0:
        if df[col].dtype in ['float64', 'int64']:
            df[col].fillna(df[col].median(), inplace=True)
        else:
            df[col].fillna(df[col].mode()[0] if len(df[col].mode()) > 0 else 'Unknown', inplace=True)

print("\nMissing values after cleaning:")
print(df.isnull().sum())

# Convert date column if exists
date_columns = [col for col in df.columns if 'date' in col.lower() or 'time' in col.lower()]
if date_columns:
    df[date_columns[0]] = pd.to_datetime(df[date_columns[0]])
    df = df.sort_values(date_columns[0])
    print(f"Sorted by date column: {date_columns[0]}")

# Calculate additional features
# Assuming typical stock data columns: Open, High, Low, Close, Volume
if all(col in df.columns for col in ['Open', 'Close']):
    df['Daily_Return'] = (df['Close'] - df['Open']) / df['Open'] * 100
    df['Price_Change'] = df['Close'] - df['Open']
    
if 'Close' in df.columns:
    df['Price_Movement'] = np.where(df['Close'] > df['Open'], 'Up', 'Down')

print("\nNew features created:")
print(df[['Daily_Return', 'Price_Change', 'Price_Movement']].head() if 'Daily_Return' in df.columns else "No typical stock columns found")

# --------------------- VISUALIZATIONS ---------------------

# Set up the style
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

# Figure 1: Comprehensive Overview
plt.figure(figsize=(20, 15))

# 1. Stock Price Trend Over Time
plt.subplot(3, 3, 1)
if 'Close' in df.columns and date_columns:
    plt.plot(df[date_columns[0]], df['Close'], linewidth=2, alpha=0.8)
    plt.title('Tesla Stock Price Trend (2010-2015)', fontsize=14, fontweight='bold')
    plt.xlabel('Date')
    plt.ylabel('Closing Price ($)')
    plt.grid(True, alpha=0.3)
    plt.xticks(rotation=45)
else:
    # Try to find price-like columns
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    if len(numeric_cols) > 0 and date_columns:
        plt.plot(df[date_columns[0]], df[numeric_cols[0]], linewidth=2, alpha=0.8)
        plt.title(f'{numeric_cols[0]} Trend Over Time', fontsize=14, fontweight='bold')
        plt.xlabel('Date')
        plt.ylabel(numeric_cols[0])
        plt.grid(True, alpha=0.3)
        plt.xticks(rotation=45)

# 2. Daily Returns Distribution
plt.subplot(3, 3, 2)
if 'Daily_Return' in df.columns:
    plt.hist(df['Daily_Return'].dropna(), bins=50, alpha=0.7, color='skyblue', edgecolor='black')
    plt.title('Distribution of Daily Returns', fontsize=14, fontweight='bold')
    plt.xlabel('Daily Return (%)')
    plt.ylabel('Frequency')
    plt.axvline(df['Daily_Return'].mean(), color='red', linestyle='--', label=f'Mean: {df["Daily_Return"].mean():.2f}%')
    plt.legend()
    plt.grid(True, alpha=0.3)

# 3. Trading Volume Over Time
plt.subplot(3, 3, 3)
if 'Volume' in df.columns and date_columns:
    plt.plot(df[date_columns[0]], df['Volume'], alpha=0.7, color='orange')
    plt.title('Trading Volume Over Time', fontsize=14, fontweight='bold')
    plt.xlabel('Date')
    plt.ylabel('Volume')
    plt.grid(True, alpha=0.3)
    plt.xticks(rotation=45)

# 4. Price Ranges (High vs Low)
plt.subplot(3, 3, 4)
if all(col in df.columns for col in ['High', 'Low']):
    plt.scatter(df['High'], df['Low'], alpha=0.6, color='green')
    plt.title('High vs Low Prices', fontsize=14, fontweight='bold')
    plt.xlabel('High Price ($)')
    plt.ylabel('Low Price ($)')
    # Add diagonal line
    max_val = max(df['High'].max(), df['Low'].max())
    min_val = min(df['High'].min(), df['Low'].min())
    plt.plot([min_val, max_val], [min_val, max_val], 'r--', alpha=0.8)
    plt.grid(True, alpha=0.3)

# 5. Volatility Analysis (Rolling Standard Deviation)
plt.subplot(3, 3, 5)
if 'Close' in df.columns:
    returns = df['Close'].pct_change()
    volatility = returns.rolling(window=30).std() * np.sqrt(252) * 100  # Annualized volatility
    plt.plot(df[date_columns[0]] if date_columns else df.index, volatility, color='purple', alpha=0.8)
    plt.title('30-Day Rolling Volatility', fontsize=14, fontweight='bold')
    plt.xlabel('Date')
    plt.ylabel('Volatility (%)')
    plt.grid(True, alpha=0.3)
    if date_columns:
        plt.xticks(rotation=45)

# 6. Price Movement Analysis
plt.subplot(3, 3, 6)
if 'Price_Movement' in df.columns:
    movement_counts = df['Price_Movement'].value_counts()
    colors = ['green', 'red']
    plt.bar(movement_counts.index, movement_counts.values, color=colors, alpha=0.7, edgecolor='black')
    plt.title('Daily Price Movement Distribution', fontsize=14, fontweight='bold')
    plt.xlabel('Price Movement')
    plt.ylabel('Count')
    
    # Add percentage labels
    total = len(df)
    for i, (movement, count) in enumerate(movement_counts.items()):
        plt.text(i, count + total*0.01, f'{count}\n({count/total*100:.1f}%)', 
                ha='center', va='bottom', fontweight='bold')
    plt.grid(True, alpha=0.3)

# 7. Monthly Performance Heatmap
plt.subplot(3, 3, 7)
if 'Close' in df.columns and date_columns:
    # Extract year and month
    df['Year'] = df[date_columns[0]].dt.year
    df['Month'] = df[date_columns[0]].dt.month
    
    # Calculate monthly returns
    monthly_data = df.groupby(['Year', 'Month'])['Close'].agg(['first', 'last']).reset_index()
    monthly_data['Monthly_Return'] = (monthly_data['last'] - monthly_data['first']) / monthly_data['first'] * 100
    
    # Create pivot table for heatmap
    heatmap_data = monthly_data.pivot(index='Month', columns='Year', values='Monthly_Return')
    
    sns.heatmap(heatmap_data, annot=True, fmt='.1f', cmap='RdYlGn', center=0,
                cbar_kws={'label': 'Monthly Return (%)'})
    plt.title('Monthly Returns Heatmap (%)', fontsize=14, fontweight='bold')
    plt.xlabel('Year')
    plt.ylabel('Month')

# 8. Correlation Heatmap
plt.subplot(3, 3, 8)
numeric_cols = df.select_dtypes(include=[np.number]).columns
if len(numeric_cols) > 1:
    correlation_matrix = df[numeric_cols].corr()
    mask = np.triu(np.ones_like(correlation_matrix, dtype=bool))
    sns.heatmap(correlation_matrix, mask=mask, annot=True, cmap='coolwarm', center=0,
                fmt='.2f', square=True, cbar_kws={"shrink": .8})
    plt.title('Correlation Matrix', fontsize=14, fontweight='bold')

# 9. Boxplot of Daily Returns by Year
plt.subplot(3, 3, 9)
if 'Daily_Return' in df.columns and 'Year' in df.columns:
    sns.boxplot(x='Year', y='Daily_Return', data=df)
    plt.title('Daily Returns Distribution by Year', fontsize=14, fontweight='bold')
    plt.xlabel('Year')
    plt.ylabel('Daily Return (%)')
    plt.xticks(rotation=45)

plt.tight_layout()
plt.show()

# --------------------- STATISTICAL ANALYSIS ---------------------
print("\n" + "="*60)
print("COMPREHENSIVE STATISTICAL ANALYSIS - TESLA STOCK (2010-2015)")
print("="*60)

print(f"Dataset Period: {df[date_columns[0]].min() if date_columns else 'N/A'} to {df[date_columns[0]].max() if date_columns else 'N/A'}")
print(f"Total Trading Days: {len(df)}")

if 'Close' in df.columns:
    print(f"\nPRICE ANALYSIS:")
    print(f"  Starting Price: ${df['Close'].iloc[0]:.2f}")
    print(f"  Ending Price: ${df['Close'].iloc[-1]:.2f}")
    print(f"  Total Return: {(df['Close'].iloc[-1] - df['Close'].iloc[0]) / df['Close'].iloc[0] * 100:.2f}%")
    print(f"  Highest Price: ${df['Close'].max():.2f}")
    print(f"  Lowest Price: ${df['Close'].min():.2f}")
    print(f"  Average Price: ${df['Close'].mean():.2f}")

if 'Volume' in df.columns:
    print(f"\nVOLUME ANALYSIS:")
    print(f"  Average Daily Volume: {df['Volume'].mean():,.0f}")
    print(f"  Highest Volume: {df['Volume'].max():,.0f}")
    print(f"  Lowest Volume: {df['Volume'].min():,.0f}")

if 'Daily_Return' in df.columns:
    print(f"\nRETURNS ANALYSIS:")
    print(f"  Average Daily Return: {df['Daily_Return'].mean():.4f}%")
    print(f"  Standard Deviation (Volatility): {df['Daily_Return'].std():.4f}%")
    print(f"  Best Day: {df['Daily_Return'].max():.4f}%")
    print(f"  Worst Day: {df['Daily_Return'].min():.4f}%")
    
    # Risk-adjusted return (assuming 252 trading days)
    annual_return = df['Daily_Return'].mean() * 252
    annual_volatility = df['Daily_Return'].std() * np.sqrt(252)
    sharpe_ratio = annual_return / annual_volatility if annual_volatility != 0 else 0
    
    print(f"  Annualized Return: {annual_return:.2f}%")
    print(f"  Annualized Volatility: {annual_volatility:.2f}%")
    print(f"  Sharpe Ratio: {sharpe_ratio:.4f}")

if 'Price_Movement' in df.columns:
    print(f"\nPRICE MOVEMENT ANALYSIS:")
    up_days = len(df[df['Price_Movement'] == 'Up'])
    down_days = len(df[df['Price_Movement'] == 'Down'])
    print(f"  Up Days: {up_days} ({up_days/len(df)*100:.1f}%)")
    print(f"  Down Days: {down_days} ({down_days/len(df)*100:.1f}%)")
    print(f"  Up/Down Ratio: {up_days/down_days if down_days > 0 else 'N/A':.2f}")

# Yearly performance analysis
if 'Close' in df.columns and 'Year' in df.columns:
    print(f"\nYEARLY PERFORMANCE:")
    yearly_perf = df.groupby('Year')['Close'].agg(['first', 'last']).reset_index()
    yearly_perf['Return'] = (yearly_perf['last'] - yearly_perf['first']) / yearly_perf['first'] * 100
    
    for _, row in yearly_perf.iterrows():
        print(f"  {int(row['Year'])}: {row['Return']:.2f}%")

# --------------------- TRADING STRATEGY INSIGHTS ---------------------
print(f"\nTRADING INSIGHTS:")
if 'Daily_Return' in df.columns:
    positive_returns = df[df['Daily_Return'] > 0]
    negative_returns = df[df['Daily_Return'] < 0]
    
    print(f"  Average Gain on Up Days: {positive_returns['Daily_Return'].mean():.4f}%")
    print(f"  Average Loss on Down Days: {negative_returns['Daily_Return'].mean():.4f}%")
    print(f"  Gain/Loss Ratio: {abs(positive_returns['Daily_Return'].mean() / negative_returns['Daily_Return'].mean()) if len(negative_returns) > 0 else 'N/A':.2f}")

print("\n" + "="*60)
print("ANALYSIS COMPLETED - TESLA STOCK PERFORMANCE (2010-2015)")
print("="*60)

# Save cleaned data and analysis results
output_dir = 'tesla_stock_analysis'
os.makedirs(output_dir, exist_ok=True)

df.to_csv(os.path.join(output_dir, 'tesla_cleaned_data.csv'), index=False)

# Save statistical summary
with open(os.path.join(output_dir, 'tesla_analysis_summary.txt'), 'w', encoding='utf-8') as f:
    f.write("TESLA STOCK ANALYSIS SUMMARY (2010-2015)\n")
    f.write("="*50 + "\n")
    f.write(f"Total Trading Days: {len(df)}\n")
    if 'Close' in df.columns:
        total_return = (df['Close'].iloc[-1] - df['Close'].iloc[0]) / df['Close'].iloc[0] * 100
        f.write(f"Total Return: {total_return:.2f}%\n")

print(f"\nAnalysis saved in: {os.path.abspath(output_dir)}")
print("Files created:")
print("  - tesla_cleaned_data.csv")
print("  - tesla_analysis_summary.txt")
print("  - Multiple visualization charts")