"""Contrôles non destructifs sur les données OHLCV brutes."""
import pandas as pd


def audit_frame(df: pd.DataFrame) -> dict:
    d = df.copy()
    d['Date'] = pd.to_datetime(d['Date'], errors='coerce')
    prices = ['Open', 'High', 'Low', 'Close', 'Adj Close']
    for c in prices + ['Volume']:
        d[c] = pd.to_numeric(d[c], errors='coerce')
    valid_ohlc = d[['Open', 'High', 'Low', 'Close']].notna().all(axis=1)
    inconsistent = valid_ohlc & ((d['High'] < d[['Open', 'Close', 'Low']].max(axis=1)) |
                                  (d['Low'] > d[['Open', 'Close', 'High']].min(axis=1)))
    close_returns = d.sort_values('Date')['Adj Close'].pct_change(fill_method=None)
    flags = {
        'invalid_date': d['Date'].isna(),
        'duplicate_date': d['Date'].duplicated(keep=False),
        'missing_value': d.isna().any(axis=1),
        'nonpositive_price': (d[prices] <= 0).any(axis=1),
        'negative_volume': d['Volume'] < 0,
        'zero_volume_warning': d['Volume'] == 0,
        'ohlc_inconsistent': inconsistent,
        'weekend_date': d['Date'].dt.dayofweek >= 5,
    }
    # Calcul dans l'ordre des dates, mais index conservé pour remonter aux lignes.
    ordered = d.sort_values('Date')
    extreme = ordered['Adj Close'].pct_change(fill_method=None).abs() > .20
    flags['extreme_adjusted_return_warning'] = extreme.reindex(d.index, fill_value=False)
    details = []
    for kind, mask in flags.items():
        for idx in d.index[mask.fillna(False)]:
            date = d.at[idx, 'Date']
            details.append({'type': kind, 'row': int(d.index.get_loc(idx)) + 2,
                            'date': date.strftime('%Y-%m-%d') if pd.notna(date) else None})
    return {
        'anomaly_details': details,
        'rows': int(len(d)),
        'date_min': str(d['Date'].min().date()) if d['Date'].notna().any() else None,
        'date_max': str(d['Date'].max().date()) if d['Date'].notna().any() else None,
        'missing_by_column': {k: int(v) for k, v in d.isna().sum().items()},
        'duplicate_dates': int(d['Date'].duplicated().sum()),
        'invalid_dates': int(d['Date'].isna().sum()),
        'nonpositive_prices': int((d[prices] <= 0).any(axis=1).sum()),
        'negative_volume': int((d['Volume'] < 0).sum()),
        'zero_volume': int((d['Volume'] == 0).sum()),
        'ohlc_inconsistencies': int(inconsistent.sum()),
        'large_abs_adj_returns_over_20pct': int((close_returns.abs() > .20).sum()),
        'weekend_rows': int((d['Date'].dt.dayofweek >= 5).sum()),
        'unsorted_dates': not d['Date'].is_monotonic_increasing,
    }
