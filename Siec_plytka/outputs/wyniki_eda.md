# Raport EDA — Defense Tech Investment (analiza wieloregionalna)

## Cel i zastrzeżenia metodologiczne

**Przyczynowość:** Korelacje i testy statystyczne opisują wyłącznie **współwystępowanie** lub **związek statystyczny w próbie** — nie są dowodem przyczynowości.

**Pokrycie danych i traktowanie braków:**
- Zbiór startupów po deduplikacji: **2197** firm Defense Tech z **62** krajów w **5** makroregionach.
- Firmy i rundy pochodzą z Crunchbase (stan na 2013 r.), czyli z tego samego zbioru co w modelach. Pominięto kategorię „Other Defense Tech”, bo trafiały do niej przypadkowe firmy.
- W analizach **nie traktujemy NaN jako 0** i nie uzupełniamy brakujących kwot finansowania (w tym `raised_amount_usd <= 0` w Crunchbase).
- Zmienne makroekonomiczne i konfliktowe są powtarzane dla każdej technologii; korelacje makro używają agregatu **kraj×rok** (jeden wiersz na parę), aby nie zawyżać N.

## Wielkość próby

- Panel `final_dataset`: **72690** wierszy, **218** krajów, **5** regionów, **6** technologii, lata **1949–2013**.
- Wiersze panelu z ujawnionym `total_funding`: **240**.
- Wiersze panelu z niepustym `startup_count`: **551**.

## Statystyki opisowe

Pełna tabela: `outputs/charts/descriptive_stats.csv`.

|   count_nonnull |   share_missing |            mean |             std |        min |           p25 |            p50 |             p75 |              max |   skewness |   kurtosis | variable                 | grain                        |
|----------------:|----------------:|----------------:|----------------:|-----------:|--------------:|---------------:|----------------:|-----------------:|-----------:|-----------:|:-------------------------|:-----------------------------|
|             240 |        0.996698 |     5.75852e+07 |     1.59585e+08 | 5000       |   1.3075e+06  |    5.035e+06   |     2.1e+07     |      1.31444e+09 |    4.58239 |   25.2343  | total_funding            | panel (kraj×technologia×rok) |
|             240 |        0.996698 |     8.60779e+06 |     2.41088e+07 | 5000       |   1.09983e+06 |    3.19275e+06 |     8.49637e+06 |      2.93e+08    |    8.58268 |   87.7468  | average_funding          | panel (kraj×technologia×rok) |
|             240 |        0.996698 |     7.26751e+06 |     2.19025e+07 | 5000       |   1e+06       |    2.68538e+06 |     6.65783e+06 |      2.93e+08    |   10.1204  |  121.946   | median_funding           | panel (kraj×technologia×rok) |
|             259 |        0.996437 |     5.84942     |    13.7324      |    1       |   1           |    1           |     3           |    100           |    3.84574 |   16.7696  | funding_rounds           | panel (kraj×technologia×rok) |
|             551 |        0.99242  |     2.88748     |     4.99618     |    1       |   1           |    1           |     2           |     41           |    4.10753 |   20.0981  | startup_count            | panel (kraj×technologia×rok) |
|            2195 |        0.81882  |    80.0105      |   521.931       |    0       |   0           |    3           |    37           |  18649           |   26.382   |  847.658   | conflict_events          | kraj×rok                     |
|            2195 |        0.81882  |  1054.43        | 16777.1         |    0       |   0           |   11           |   265.5         | 772463           |   44.4067  | 2035.43    | conflict_intensity       | kraj×rok                     |
|            6516 |        0.462154 | 11681.5         | 68169.4         |    0       | 113.298       |  837.454       |  4385.36        |      1.06167e+06 |   10.373   |  114.969   | military_spending        | kraj×rok                     |
|            6130 |        0.494016 |     6.6888      |    53.4762      | -100       |  -3.7261      |    2.43726     |    10.5586      |   3072.72        |   37.0205  | 1905.77    | military_spending_growth | kraj×rok                     |
|            6679 |        0.4487   |     0.0286449   |     0.0336694   |    0       |   0.0121778   |    0.0202783   |     0.0334288   |      1.1735      |    8.92351 |  217.539   | defense_gdp_ratio        | kraj×rok                     |
|            9276 |        0.234338 |  7296           | 14931.9         |   11.8013  | 472.056       | 1558.46        |  6580.59        | 204264           |    4.52739 |   30.6057  | gdp_per_capita           | kraj×rok                     |
|            8927 |        0.263145 |     3.87369     |     6.90334     |  -64.0471  |   1.24266     |    3.94569     |     6.54894     |    149.973       |    1.99222 |   45.7802  | gdp_growth_pct           | kraj×rok                     |
|            1523 |        0.874288 |     0.894136    |     0.899084    |    0.00544 |   0.2344      |    0.55215     |     1.25375     |      4.28533     |    1.40271 |    1.28927 | rd_pct_gdp               | kraj×rok                     |
|             902 |        0.925547 | 17277.5         | 45169.3         |    8.442   | 335.451       | 2053.26        | 10608.1         | 342664           |    4.44353 |   22.2026  | rd_expenditure_eur_m     | kraj×rok                     |
|             811 |        0.933058 |     8.97446     |    15.5734      |  -74.6407  |   2.48577     |    7.90125     |    14.1722      |    172.384       |    1.76823 |   20.987   | rd_growth                | kraj×rok                     |
|            2007 |        0.834338 |    33.1056      |   220.544       |    1       |   1           |    3           |    11           |   4296           |   13.9215  |  218.269   | ecosystem_startup_count  | kraj×rok                     |
|             622 |        0.948659 |     6.45441e+08 |     4.54122e+09 | 2000       |   1.2125e+06  |    1.44004e+07 |     1.16831e+08 |      6.42057e+10 |   10.5404  |  120.134   | ecosystem_funding_usd    | kraj×rok                     |

## Diagnostyka normalności i uzasadnienie metod nieparametrycznych

Wszystkie badane zmienne ekonomiczne, konfliktowe i inwestycyjne wykazują silną skośność prawostronną oraz odrzucenie hipotezy normalności w teście Shapiro–Wilka (p < 0,001). Z tego względu w analizie podstawowej wybrano testy nieparametryczne (**Kruskal–Wallis**, **Spearman**, **chi-kwadrat**), odporne na wartości odstające i brak normalności.

| variable                | grain    |   n_total |   n_tested |   shapiro_w |   shapiro_p |   skewness |   kurtosis | normal_at_0_05   |
|:------------------------|:---------|----------:|-----------:|------------:|------------:|-----------:|-----------:|:-----------------|
| total_funding           | panel    |       240 |        240 |   0.398838  | 1.53883e-27 |    4.58239 |   25.2343  | False            |
| startup_count           | panel    |       551 |        551 |   0.432575  | 2.54421e-38 |    4.10753 |   20.0981  | False            |
| military_spending       | kraj×rok |      6516 |       5000 |   0.135042  | 1.90176e-92 |   10.373   |  114.969   | False            |
| gdp_per_capita          | kraj×rok |      9276 |       5000 |   0.499359  | 3.54509e-80 |    4.52739 |   30.6057  | False            |
| rd_pct_gdp              | kraj×rok |      1523 |       1523 |   0.827358  | 1.12582e-37 |    1.40271 |    1.28927 | False            |
| conflict_intensity      | kraj×rok |      2195 |       2195 |   0.0253831 | 1.89754e-74 |   44.4067  | 2035.43    | False            |
| ecosystem_startup_count | kraj×rok |      2007 |       2007 |   0.111824  | 1.62523e-70 |   13.9215  |  218.269   | False            |

### Porównanie wrażliwości: Pearson r vs Spearman rho

| pair                                                      |   n |   pearson_r |   pearson_p |   spearman_rho |   spearman_p |
|:----------------------------------------------------------|----:|------------:|------------:|---------------:|-------------:|
| military_spending vs defense_funding_sum (kraj×rok)       | 141 |    0.767554 | 1.24221e-28 |       0.566343 |  2.49222e-13 |
| conflict_intensity vs defense_funding_sum (kraj×rok)      |  74 |   -0.129531 | 0.27136     |      -0.274559 |  0.0179174   |
| rd_pct_gdp vs defense_startup_sum (kraj×rok)              | 223 |    0.280917 | 2.06771e-05 |       0.297658 |  6.0984e-06  |
| ecosystem_startup_count vs defense_funding_sum (kraj×rok) | 142 |    0.856476 | 4.8663e-42  |       0.530911 |  1.07139e-11 |

## Rozkłady firm według technologii i regionów

### Według technologii

| technologia                   |   liczba_firm |
|:------------------------------|--------------:|
| Cybersecurity                 |           854 |
| Aerospace & Space             |           788 |
| Sensors & Communications      |           441 |
| Autonomous Systems & Robotics |            66 |
| AI & Decision Support         |            26 |
| Defense Software              |            22 |

### Według makroregionu

| region      |   liczba_firm |
|:------------|--------------:|
| Americas    |          1641 |
| Europe      |           361 |
| Asia        |           144 |
| Middle East |            48 |
| Africa      |             3 |

## Testy statystyczne (korekta Holma–Bonferroniego)

| Test | Statystyka | n | p surowe | p Holm | Uwagi |
|------|------------|---|----------|--------|-------|
| Kruskal–Wallis: total_funding wg technologii | H=11.9047 | 240 | 0.0361 | 0.0722 | AI & Decision Support: n=6, Aerospace & Space: n=74, Autonomous Systems & Robotics: n=16, Cybersecurity: n=80, Defense Software: n=5, Sensors & Communications: n=59 |
| Kruskal–Wallis: total_funding wg regionu | H=40.0978 | 240 | <0.001 | <0.001 | Americas: n=83, Asia: n=29, Europe: n=113, Middle East: n=15 |
| Chi-kwadrat: region × technologia (startups_clean) | chi2=30.2652 | 2197 | 0.0657 | 0.0722 | dof=20; min_expected=0.03 (14 komórek <5 — przybliżenie ostrożne) |
| Chi-kwadrat: technologia × ujawnienie finansowania (startups_clean) | chi2=18.4495 | 2197 | 0.0024 | 0.0097 | dof=5; min_expected=7.86 |
| Spearman: military_spending vs defense_funding_sum (kraj×rok) | rho=0.5663 | 141 | <0.001 | <0.001 | Agregat kraj×rok; współwystępowanie w próbie |
| Spearman: military_spending vs defense_startup_sum (kraj×rok) | rho=0.5960 | 343 | <0.001 | <0.001 | Agregat kraj×rok |
| Spearman: conflict_intensity vs defense_funding_sum (kraj×rok) | rho=-0.2746 | 74 | 0.0179 | 0.0538 | Agregat kraj×rok; brak interpretacji przyczynowej |
| Spearman: rd_pct_gdp vs defense_startup_sum (kraj×rok) | rho=0.2977 | 223 | <0.001 | <0.001 | World Bank R&D % PKB; agregat kraj×rok |
| Spearman: ecosystem_startup_count vs defense_funding_sum (kraj×rok) | rho=0.5309 | 142 | <0.001 | <0.001 | Ekosystem ogółem (CB+YC) vs finansowanie Defense Tech |

## Pliki wykresów

- `startups_by_technology.png`
- `startups_by_region.png`
- `region_tech_heatmap.png`
- `funding_by_region.png`
- `funding_by_technology.png`
- `funding_over_time.png`
- `conflict_vs_funding.png`
- `military_vs_funding.png`
- `ecosystem_vs_funding.png`
- `spearman_heatmap.png`
- `rd_vs_startups.png`

## Zależność obserwacji i interpretacja

Obserwacje panelowe dla kolejnych lat tego samego kraju/regionu nie są w pełni niezależne (autokorelacja czasowa); p-wartości należy interpretować ostrożnie i opisowo.