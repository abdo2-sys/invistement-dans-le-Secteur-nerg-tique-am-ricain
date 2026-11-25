<<<<<<< HEAD
# B04 — Livrable D02 : Données et audit (XLE / SPY)

**Objectif du professeur :** script de collecte ou import, snapshot daté, dictionnaire des données, contrôles qualité et graphique de cohérence. **Acceptation :** rechargement possible et anomalies identifiées.

## Démarrage sous Windows / VS Code (PowerShell)

Ouvrir ce dossier dans VS Code, puis :

```powershell
py -3 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m scripts.run_d02
```

Le dernier appel nécessite Internet et télécharge les **vraies** données XLE et SPY (Yahoo Finance via yfinance). Les données de marché ne sont **pas** préchargées dans cette archive : les cours réels et les résultats d'audit doivent être obtenus par exécution, sans les inventer.

## Recharger les snapshots sans connexion

Après une première collecte réussie :

```powershell
.\.venv\Scripts\python.exe -m scripts.run_d02 --offline
```

Le mode `--offline` prend le snapshot daté le plus récent de chaque ETF. Les fichiers `.json` associés contiennent la provenance et l'empreinte SHA-256 : une modification du CSV est détectée au rechargement.

## Fichiers produits par le pipeline

- `data/raw/XLE_YYYYMMDDTHHMMSSZ.csv` et `SPY_...csv` : snapshots bruts datés, avec métadonnées JSON.
- `data/processed/XLE_SPY_daily.csv` : séries synchronisées, rendements et volatilité.
- `reports/audit_results.json` : nombres et **dates/lignes des anomalies**.
- `reports/D02_audit_report.md` : rapport d'audit à commenter après exécution.
- `reports/figures/coherence_xle_spy.png` : prix ajustés normalisés, rendements, volatilité.

## Démonstration du critère d'acceptation

1. Lancer `pytest -q` : les tests vérifient la sauvegarde/relecture identique, la détection de corruption et la détection d'anomalies injectées artificiellement (High incohérent, volume négatif, date en double).
2. Lancer le pipeline en ligne, vérifier les snapshots et le rapport.
3. Relancer avec `--offline`, sans accès réseau : les données doivent être rechargées.
4. Consulter les détails datés des anomalies dans `reports/audit_results.json` ; vérifier manuellement les alertes de rendements extrêmes avant toute décision de correction.

## Protocole B04

- XLE : actif principal ; SPY : benchmark.
- Période : 2018-01-01 au 2026-10-30 inclus.
- Train : 2018–2022 ; validation : 2023–2024 ; test : 2025–2026-10-30.
- OHLC non ajustés et `Adj Close` séparé ; rendements calculés sur `Adj Close`.
- Aucune interpolation implicite des dates de marché manquantes ; synchronisation par dates communes.
- Les seuils de régimes de volatilité et modèles prédictifs relèvent des livrables suivants ; ne pas les ajuster sur validation/test.

**Important :** le test avec anomalies artificielles prouve le fonctionnement du détecteur ; il ne prétend pas que ces anomalies existent dans les données réelles. Les résultats de la collecte en ligne doivent être vérifiés et documentés avant remise.


## D03 — Économétrie de la moyenne

Après exécution du D02, lancer :

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m scripts.run_d03
```

Entrée : `data/processed/XLE_SPY_daily.csv` (créé par D02).
Sorties : `reports/D03_forecasts.csv`, `reports/D03_metrics.csv`,
`reports/D03_diagnostics.json`, `reports/D03_comparison.md`,
`reports/figures/D03_previsions_test.png`.

Le pipeline utilise des prévisions à un pas, une mise à jour après observation,
et une sélection des modèles sur validation. Les ordres sont fixés à titre
de configuration initiale ; il reste à examiner et justifier les diagnostics,
la saisonnalité et la robustesse avant la remise.
=======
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
>>>>>>> 45fa91d55e6fa60cf9c99156f76841631a3badfc
