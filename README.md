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
