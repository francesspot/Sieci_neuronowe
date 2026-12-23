# Wyniki modeli

## Zbiór danych

- Jeden wiersz: region × technologia × rok.
- Regiony: Americas, Asia, Europe, Middle East.
- Trening: lata [2004, 2005, 2006, 2007, 2008], 120 wierszy, klasy {'0': 90, '1': 30}.
- Test: lata [2009, 2010, 2011], 72 wierszy, klasy {'0': 55, '1': 17}.
- Klasa „wysokie”: finansowanie z lat t+1 i t+2 powyżej 43.77 mln USD (kwantyl 0.75 policzony na treningu).

## Dobór ustawień sieci (walidacja krocząca na treningu)

| Solver | alfa | Macro F1 | ROC-AUC |
| --- | ---: | ---: | ---: |
| lbfgs | 0.01 | 0.886 ± 0.051 | 0.977 |
| lbfgs | 0.1 | 0.886 ± 0.051 | 0.974 |
| lbfgs | 1.0 | 0.886 ± 0.051 | 0.984 |
| lbfgs | 5.0 | 0.867 ± 0.031 | 0.975 |
| adam | 0.01 | 0.904 ± 0.073 | 0.975 |
| adam | 0.1 | 0.886 ± 0.051 | 0.971 |
| adam | 1.0 | 0.886 ± 0.051 | 0.975 |
| adam | 5.0 | 0.886 ± 0.051 | 0.978 |

Wybrano: solver adam, alfa 0.01.

## Przebieg uczenia wybranej sieci

- Wejścia: 29, neurony ukryte: 16, parametry: 497.
- Liczba iteracji: 680, końcowa strata: 0.0524.
- Trafność na treningu: 0.992, na teście: 0.889.

## Wyniki na zbiorze testowym

| Model | Accuracy | Precision | Recall | Macro F1 | ROC-AUC |
| --- | ---: | ---: | ---: | ---: | ---: |
| Klasa większościowa | 0.764 | 0.000 | 0.000 | 0.433 | 0.500 |
| Drzewo decyzyjne | 0.833 | 0.600 | 0.882 | 0.798 | 0.881 |
| Naiwny Bayes | 0.792 | 0.538 | 0.824 | 0.751 | 0.818 |
| Sieć MLP (1×16) | 0.889 | 0.909 | 0.588 | 0.823 | 0.896 |

## Sieć dla 50 ziaren losowych

| Metryka | Średnia | Odch. std | Min | Max |
| --- | ---: | ---: | ---: | ---: |
| accuracy | 0.891 | 0.016 | 0.861 | 0.917 |
| precision | 0.867 | 0.061 | 0.750 | 1.000 |
| recall | 0.644 | 0.080 | 0.471 | 0.824 |
| f1_macro | 0.833 | 0.029 | 0.765 | 0.884 |
| roc_auc | 0.894 | 0.028 | 0.811 | 0.939 |
