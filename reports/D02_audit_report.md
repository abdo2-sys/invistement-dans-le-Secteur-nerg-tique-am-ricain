# D02 — Rapport d’audit XLE/SPY

Exécution UTC : 2026-11-20T12:46:43.664308+00:00

## Périmètre
Données journalières XLE et SPY, 2018-01-01 à 2026-10-30.
Source : Yahoo Finance via yfinance ; OHLC bruts et Adj Close séparé.

## Contrôles automatiques
```json
{
  "XLE": {
    "anomaly_details": [
      {
        "type": "extreme_adjusted_return_warning",
        "row": 550,
        "date": "2020-03-09"
      }
    ],
    "rows": 2220,
    "date_min": "2018-01-02",
    "date_max": "2026-10-30",
    "missing_by_column": {
      "Date": 0,
      "Open": 0,
      "High": 0,
      "Low": 0,
      "Close": 0,
      "Adj Close": 0,
      "Volume": 0
    },
    "duplicate_dates": 0,
    "invalid_dates": 0,
    "nonpositive_prices": 0,
    "negative_volume": 0,
    "zero_volume": 0,
    "ohlc_inconsistencies": 0,
    "large_abs_adj_returns_over_20pct": 1,
    "weekend_rows": 0,
    "unsorted_dates": false
  },
  "SPY": {
    "anomaly_details": [],
    "rows": 2220,
    "date_min": "2018-01-02",
    "date_max": "2026-10-30",
    "missing_by_column": {
      "Date": 0,
      "Open": 0,
      "High": 0,
      "Low": 0,
      "Close": 0,
      "Adj Close": 0,
      "Volume": 0
    },
    "duplicate_dates": 0,
    "invalid_dates": 0,
    "nonpositive_prices": 0,
    "negative_volume": 0,
    "zero_volume": 0,
    "ohlc_inconsistencies": 0,
    "large_abs_adj_returns_over_20pct": 0,
    "weekend_rows": 0,
    "unsorted_dates": false
  },
  "synchronization": {
    "xle_rows": 2220,
    "spy_rows": 2220,
    "common_rows": 2220,
    "xle_dates_without_spy": 0,
    "spy_dates_without_xle": 0
  }
}
```

## Liste détaillée des anomalies
Voir `anomaly_details.csv` (ticker, type, ligne CSV, date) et `audit_results.json`.

## Interprétation
Les rendements extrêmes signalés sont des alertes à examiner, non des erreurs démontrées.
Les jours fériés et week-ends sans séance ne sont pas considérés comme des valeurs manquantes.
Les différences de calendrier XLE/SPY sont rapportées, sans imputation.

## Limites et vérification manuelle
- Vérifier les variations extrêmes avec une source indépendante et les opérations sur titres.
- Confirmer la convention des ajustements et l’utilisation des dividendes.
- Vérifier la date et la disponibilité réelle des observations les plus récentes.
- Les seuils des régimes B04 seront appris sur train seulement.

## Figure
![Graphiques de cohérence](figures/coherence_xle_spy.png)