"""Exécuter depuis la racine : python -m scripts.run_d02 [--offline]."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
from src.data import TICKERS, download_one, load_snapshot, save_snapshot
from src.audit import audit_frame
from src.features import prepare, synchronize

ROOT = Path(__file__).resolve().parents[1]


def main(offline=False):
    raw, audits, processed = {}, {}, {}
    for ticker in TICKERS:
        if offline:
            snapshots = sorted((ROOT / 'data' / 'raw').glob(f'{ticker}_*.csv'))
            if not snapshots:
                raise FileNotFoundError(f'Aucun snapshot {ticker} pour le mode --offline')
            path = snapshots[-1]
            frame = load_snapshot(path)
        else:
            frame = download_one(ticker)
            path = save_snapshot(frame, ticker, ROOT)
        print(f'{ticker}: {len(frame)} lignes depuis {path}')
        raw[ticker] = frame
        audits[ticker] = audit_frame(frame)
        processed[ticker] = prepare(frame, ticker)
    merged = synchronize(processed['XLE'], processed['SPY'])
    (ROOT / 'data' / 'processed').mkdir(parents=True, exist_ok=True)
    (ROOT / 'reports' / 'figures').mkdir(parents=True, exist_ok=True)
    merged.to_csv(ROOT / 'data' / 'processed' / 'XLE_SPY_daily.csv', index=False)
    audits['synchronization'] = {'xle_rows': len(raw['XLE']), 'spy_rows': len(raw['SPY']),
                                  'common_rows': len(merged),
                                  'xle_dates_without_spy': len(raw['XLE']) - len(merged),
                                  'spy_dates_without_xle': len(raw['SPY']) - len(merged)}
    detail_rows = [{'ticker': ticker, **item}
                   for ticker in TICKERS for item in audits[ticker]['anomaly_details']]
    pd.DataFrame(detail_rows, columns=['ticker', 'type', 'row', 'date']).to_csv(
        ROOT / 'reports' / 'anomaly_details.csv', index=False)
    (ROOT / 'reports' / 'audit_results.json').write_text(
        json.dumps(audits, ensure_ascii=False, indent=2), encoding='utf-8')
    fig, axes = plt.subplots(3, 1, figsize=(11, 11), sharex=True)
    prices = merged[['xle_adj_close', 'spy_adj_close']].div(merged[['xle_adj_close', 'spy_adj_close']].iloc[0]).mul(100)
    axes[0].plot(merged['Date'], prices['xle_adj_close'], label='XLE')
    axes[0].plot(merged['Date'], prices['spy_adj_close'], label='SPY')
    axes[0].set_title('Prix ajustés normalisés (base 100)'); axes[0].legend()
    axes[1].plot(merged['Date'], merged['xle_return_simple'] * 100)
    axes[1].set_title('Rendements simples XLE (%)')
    axes[2].plot(merged['Date'], merged['xle_volatility_20d'] * 100)
    axes[2].set_title('Volatilité historique XLE sur 20 séances (annualisée, %)')
    for ax in axes: ax.grid(alpha=.25)
    fig.tight_layout()
    fig.savefig(ROOT / 'reports' / 'figures' / 'coherence_xle_spy.png', dpi=160)
    plt.close(fig)
    report = ['# D02 — Rapport d’audit XLE/SPY', '',
              f'Exécution UTC : {datetime.now(timezone.utc).isoformat()}', '',
              '## Périmètre', 'Données journalières XLE et SPY, 2018-01-01 à 2026-10-30.',
              'Source : Yahoo Finance via yfinance ; OHLC bruts et Adj Close séparé.', '',
              '## Contrôles automatiques', '```json', json.dumps(audits, ensure_ascii=False, indent=2), '```', '',
              '## Liste détaillée des anomalies',
              'Voir `anomaly_details.csv` (ticker, type, ligne CSV, date) et `audit_results.json`.', '',
              '## Interprétation', 'Les rendements extrêmes signalés sont des alertes à examiner, non des erreurs démontrées.',
              'Les jours fériés et week-ends sans séance ne sont pas considérés comme des valeurs manquantes.',
              'Les différences de calendrier XLE/SPY sont rapportées, sans imputation.', '',
              '## Limites et vérification manuelle',
              '- Vérifier les variations extrêmes avec une source indépendante et les opérations sur titres.',
              '- Confirmer la convention des ajustements et l’utilisation des dividendes.',
              '- Vérifier la date et la disponibilité réelle des observations les plus récentes.',
              '- Les seuils des régimes B04 seront appris sur train seulement.', '',
              '## Figure', '![Graphiques de cohérence](figures/coherence_xle_spy.png)']
    (ROOT / 'reports' / 'D02_audit_report.md').write_text('\n'.join(report), encoding='utf-8')
    print('D02 terminé. Consulter reports/D02_audit_report.md')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--offline', action='store_true', help='Rejouer les derniers snapshots locaux')
    main(parser.parse_args().offline)
