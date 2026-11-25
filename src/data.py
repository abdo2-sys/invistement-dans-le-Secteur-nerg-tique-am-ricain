"""Téléchargement reproductible des séries OHLCV et snapshots immuables."""
from datetime import datetime, timezone
from pathlib import Path
import json
import hashlib
import pandas as pd

TICKERS = ('XLE', 'SPY')
START = '2018-01-01'
END_EXCLUSIVE = '2026-10-31'
COLUMNS = ['Open', 'High', 'Low', 'Close', 'Adj Close', 'Volume']


def download_one(ticker: str, start=START, end=END_EXCLUSIVE) -> pd.DataFrame:
    import yfinance as yf
    if ticker not in TICKERS:
        raise ValueError(f'Ticker non autorisé: {ticker}')
    df = yf.download(ticker, start=start, end=end, interval='1d',
                     auto_adjust=False, actions=False, progress=False, threads=False)
    if df.empty:
        raise RuntimeError(f'Aucune donnée téléchargée pour {ticker}')
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df.reset_index()
    if 'Date' not in df:
        raise ValueError('Colonne Date absente')
    required = ['Date'] + COLUMNS
    missing = set(required) - set(df.columns)
    if missing:
        raise ValueError(f'Colonnes absentes pour {ticker}: {sorted(missing)}')
    df = df[required].copy()
    df['Date'] = pd.to_datetime(df['Date']).dt.tz_localize(None)
    return df.sort_values('Date').reset_index(drop=True)


def save_snapshot(df: pd.DataFrame, ticker: str, root: Path, acquired_at=None):
    acquired_at = acquired_at or datetime.now(timezone.utc)
    stamp = acquired_at.strftime('%Y%m%dT%H%M%SZ')
    directory = root / 'data' / 'raw'
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f'{ticker}_{stamp}.csv'
    if path.exists():
        raise FileExistsError(f'Snapshot déjà existant : {path}')
    df.to_csv(path, index=False)
    checksum = hashlib.sha256(path.read_bytes()).hexdigest()
    metadata = {'sha256': checksum, 'ticker': ticker, 'source': 'Yahoo Finance via yfinance',
                'acquired_at_utc': acquired_at.isoformat(), 'start_inclusive': START,
                'end_exclusive': END_EXCLUSIVE, 'frequency': '1d',
                'timezone_of_session': 'America/New_York',
                'adjustment': 'auto_adjust=False; OHLC bruts, Adj Close fourni séparément',
                'rows': len(df), 'filename': path.name}
    path.with_suffix('.json').write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding='utf-8')
    return path


def load_snapshot(path: Path) -> pd.DataFrame:
    path = Path(path)
    meta_path = path.with_suffix('.json')
    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding='utf-8'))
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        if meta.get('sha256') and actual != meta['sha256']:
            raise ValueError(f'Snapshot modifié ou corrompu : {path}')
    df = pd.read_csv(path, parse_dates=['Date'])
    missing = set(['Date'] + COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f'Colonnes manquantes : {sorted(missing)}')
    return df
