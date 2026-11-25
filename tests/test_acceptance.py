"""Tests des deux critères d’acceptation, sans Internet."""
from datetime import datetime, timezone
import pandas as pd
import pytest
from src.data import save_snapshot, load_snapshot
from src.audit import audit_frame


def example():
    return pd.DataFrame({
        'Date': pd.to_datetime(['2022-01-03', '2022-01-04', '2022-01-05']),
        'Open': [100., 101., 102.], 'High': [102., 103., 104.],
        'Low': [99., 100., 101.], 'Close': [101., 102., 103.],
        'Adj Close': [100., 101., 102.], 'Volume': [1000, 1100, 1200]})


def test_reload_identical_without_network(tmp_path):
    original = example()
    path = save_snapshot(original, 'XLE', tmp_path,
                         datetime(2026, 11, 16, 12, tzinfo=timezone.utc))
    pd.testing.assert_frame_equal(original, load_snapshot(path), check_freq=False)
    assert path.with_suffix('.json').exists()


def test_tampered_snapshot_is_rejected(tmp_path):
    path = save_snapshot(example(), 'SPY', tmp_path)
    path.write_text(path.read_text().replace('1000', '9999'))
    with pytest.raises(ValueError, match='modifié ou corrompu'):
        load_snapshot(path)


def test_known_anomalies_are_identified_with_dates():
    frame = example()
    frame.loc[1, 'High'] = 80.0
    frame.loc[2, 'Volume'] = -1
    frame.loc[2, 'Date'] = frame.loc[1, 'Date']
    result = audit_frame(frame)
    assert result['ohlc_inconsistencies'] == 1
    assert result['negative_volume'] == 1
    assert result['duplicate_dates'] >= 1
    types = {a['type'] for a in result['anomaly_details']}
    assert {'ohlc_inconsistent', 'negative_volume', 'duplicate_date'} <= types
    assert any(a['date'] == '2022-01-04' for a in result['anomaly_details'])
