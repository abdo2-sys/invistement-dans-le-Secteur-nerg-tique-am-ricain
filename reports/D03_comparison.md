# D03 — Économétrie de la moyenne (XLE)

Exécution UTC : 2026-11-20T12:47:26.310644+00:00

## Protocole
Cible : rendement logarithmique de XLE à une séance.
Variable exogène SARIMAX : rendement SPY retardé d'une séance.
Apprentissage : 2018–2022.
Validation : 2023–2024.
Test : 2025–2026-10-30.

Prévisions one-step-ahead : chaque prévision utilise
uniquement les informations disponibles avant la date cible.
L'état est actualisé après observation du rendement réel.

Modèles comparés : Naif, Naif_Dernier, ARIMA, SARIMA, SARIMAX.
Choix du modèle par RMSE de validation uniquement.
Réentraînement sur train+validation avant le test.
Ordres des modèles économétriques fixés a priori.

## Comparaison

   periode       modele      MAE     RMSE
validation         Naif 0.009892 0.012923
validation Naif_Dernier 0.013722 0.017736
validation        ARIMA 0.009955 0.012993
validation       SARIMA 0.010036 0.013057
validation      SARIMAX 0.009915 0.013002
      test         Naif 0.011186 0.015173
      test Naif_Dernier 0.015859 0.021431
      test        ARIMA 0.011204 0.015164
      test       SARIMA 0.011196 0.015155
      test      SARIMAX 0.011050 0.014979

**Modèle sélectionné sur validation : Naif**

## Diagnostics
```json
{
  "train": {
    "adf_pvalue": 9.377596115569692e-21
  },
  "ARIMA": {
    "ljung_box_pvalue_lag10": 4.995953765668944e-07
  },
  "SARIMA": {
    "ljung_box_pvalue_lag10": 7.583073168374173e-06
  },
  "SARIMAX": {
    "ljung_box_pvalue_lag10": 3.0663255096063548e-06
  }
}
```

## Discussion
- Comparer les performances au modèle Naif à rendement nul.
- Vérifier la significativité des écarts de métriques.
- Examiner l'autocorrélation des résidus.
- Justifier l'hypothèse de saisonnalité de 5 séances.
- Étudier la stabilité des performances dans le temps.
- Les ordres proposés ne constituent pas une optimisation exhaustive.

![Prévisions sur le test](figures/D03_previsions_test.png)