# Dictionnaire des données — B04

| Variable | Type | Unité | Description |
|---|---|---|---|
| Date | date | séance US | Date de cotation (America/New_York) |
| Open | float | USD/part | Prix d'ouverture non ajusté |
| High | float | USD/part | Plus haut non ajusté |
| Low | float | USD/part | Plus bas non ajusté |
| Close | float | USD/part | Prix de clôture non ajusté |
| Adj Close | float | USD/part | Clôture ajustée selon la source (dividendes et splits) |
| Volume | entier | parts | Volume rapporté par la source |
| return_simple | float | fraction | AdjClose(t)/AdjClose(t-1)-1 |
| return_log | float | fraction | ln(AdjClose(t)/AdjClose(t-1)) |
| volatility_20d | float | fraction annualisée | Écart-type glissant des 20 derniers rendements log × sqrt(252) |
| split | texte | — | train, validation, test, outside |

Les valeurs manquantes initiales des rendements et de la volatilité glissante sont attendues. Les ajustements de la source doivent être documentés et vérifiés indépendamment pour les événements exceptionnels.
