# Provenance et reproductibilité

- Instruments : XLE (principal), SPY (benchmark).
- Source : Yahoo Finance, via la bibliothèque Python `yfinance`.
- Fréquence : 1 séance / ligne ; calendrier de cotation américain, fuseau America/New_York.
- Période demandée : du 2018-01-01 inclus au 2026-10-31 exclu.
- Collecte : `auto_adjust=False`, OHLC bruts, `Adj Close` distinct ; rendements calculés à partir d'`Adj Close`.
- Chaque téléchargement produit un CSV daté UTC et un fichier JSON de métadonnées.
- Les fichiers bruts ne sont jamais corrigés automatiquement ; les alertes figurent dans le rapport.
- Les fichiers `data/raw/*.csv` et leurs JSON doivent être conservés pour la remise et le mode hors ligne.
- Pour vérifier la disponibilité/licence et les ajustements, consulter la documentation de yfinance et la source primaire.
