1. Identification du Binôme & Responsabilités

- Membre 1 : BOUNOUALA Ilyas — Responsable Data & Économétrie (Pipeline de données, modèles ARIMA/SARIMAX, GARCH)
- Membre 2 : AITMANSOUR Abderrahmane — Responsable ML/DL & Application Web (Modèles ML/PyTorch, Stratégie, Interface Streamlit)

2. Ticker & Périmètre de Marché

- Actif sous-jacent principal :`XLE` (Energy Select Sector SPDR Fund - Secteur énergétique US)
- Actif de référence (Benchmark) : `SPY` (SPDR S&P 500 ETF Trust)
- Fréquence : Journalière (Daily OHLCV)
- Découpage Temporel Temporellement Étanche :
  - Apprentissage (Train) : 01/01/2018 - 31/12/2022
  - Validation (Val) : 01/01/2023 - 31/12/2024
  - Test (Test Hors Echantillon) : 01/01/2025 - 30/10/2026

3. Question Scientifique de Recherche (Variante B04)

> Question : Les changements brusques de dynamique dégradent-ils davantage les modèles linéaires que les approches non linéaires ?

- Expérience distinctive : Comparer les performances de prédiction et de trading dans deux régimes de volatilité distincts (calme vs instable) détectés sans fuite d'information future (no data leakage).
- Angle de discussion : Stabilité temporelle des algorithmes et résistance aux ruptures de marché dans le secteur énergétique.

4. Architecture de l'Application Streamlit

L'application Web est articulée autour de 6 modules fonctionnels obligatoires :

1. `01-Market Data` : Visualisation, contrôle qualité et historique des données XLE et SPY.
2. `02-Model Laboratory` : Entraînement et comparaison des modèles (Naïf, ARIMA, SARIMAX, Ridge, Random Forest, MLP).
3. `03-Risk Management` : Estimation de la volatilité conditionnelle GARCH(1,1), Value-at-Risk (VaR) et Expected Shortfall (ES).
4. `04-Trading Strategy` : Génération des signaux explicites (*Acheter* / *Liquidité*) selon prédictions et contraintes de risque.
5. `05-Backtesting` : Simulation des 100 000 USD initiaux, frais de transaction (0,10%), et comparaison face au Buy & Hold.
6. `06-Paper Trading` : Suivi quotidien simulé sur de nouvelles séances réelles avec journal exportable.

5. Diagramme du Flux de Données

```text
[yfinance API / Snapshot Local]
               │
               ▼
      [01. Market Data] ──► (Nettoyage & Séparation Temporelle)
               │
       ┌───────┴────────────────┐
       ▼                        ▼
[02. Model Lab]         [03. Risk Management]
 (Prévision Rendement)    (Volatilité GARCH / VaR)
       │                        │
       └───────┬────────────────┘
               ▼
    [04. Trading Strategy] ──► (Signal : ACHETER / CASH)
               │
       ┌───────┴────────────────┐
       ▼                        ▼
[05. Backtest (Passé)]   [06. Paper Trading (Présent)]
