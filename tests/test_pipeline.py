import pandas as pd
from src.audit import audit_frame
from src.features import prepare, synchronize


def sample():
    return pd.DataFrame({'Date': pd.to_datetime(['2022-12-30', '2023-01-03', '2025-01-02']),
                         'Open': [10., 11., 12.], 'High': [11., 12., 13.],
                         'Low': [9., 10., 11.], 'Close': [10., 11., 12.],
                         'Adj Close': [9., 10., 11.], 'Volume': [100, 200, 300]})


def test_audit_clean():
    a = audit_frame(sample())
    assert a['duplicate_dates'] == 0
    assert a['ohlc_inconsistencies'] == 0


def test_audit_bad_high():
    df = sample()
    df.loc[0, 'High'] = 8
    assert audit_frame(df)['ohlc_inconsistencies'] == 1


def test_split_and_returns():
    d = prepare(sample(), 'XLE')
    assert d['split'].tolist() == ['train', 'validation', 'test']
    assert pd.isna(d['return_simple'].iloc[0])
    assert abs(d['return_simple'].iloc[1] - (10/9 - 1)) < 1e-12


def test_sync():
    d = prepare(sample(), 'XLE')
    assert len(synchronize(d, prepare(sample(), 'SPY'))) == 3
