# Klasyfikacja finansowania Defense Tech płytką siecią neuronową

Projekt z przedmiotu **Podstawy sieci neuronowych** (sieć płytka, dane tabelaryczne).
Autorzy: Jakub Konieczko (284147), Franciszek Pora (284188).

Pytanie projektu: czy firmy z danego regionu i danej technologii dostaną w ciągu dwóch następnych lat **wysokie** finansowanie? Jeden wiersz danych to region × technologia × rok. Sieć `MLPClassifier` (1 warstwa ukryta, 16 neuronów ReLU) jest porównana z drzewem decyzyjnym, naiwnym Bayesem i klasą większościową.

**Zacznij od notatnika [`notebooks/projekt.ipynb`](notebooks/projekt.ipynb)**. Zawiera całość: analizę danych, uczenie, wyniki i wnioski.

## Uruchomienie

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python main.py --eda             # analiza statystyczna
python main.py --train           # uczenie i ocena modeli
python -m unittest discover -s tests
```

Danych nie ma w repozytorium. Najpierw trzeba je pobrać i przetworzyć, tak żeby powstał folder `data/processed/` (opis niżej).

## Wyniki na zbiorze testowym (lata 2009–2011, 72 wiersze)

| Model | Macro F1 | ROC-AUC |
| --- | ---: | ---: |
| Klasa większościowa | 0,433 | 0,500 |
| Naiwny Bayes | 0,751 | 0,818 |
| Drzewo decyzyjne | 0,798 | 0,881 |
| Sieć MLP (średnia z 50 ziaren) | 0,833 ± 0,029 | 0,894 ± 0,028 |

Pełne tabele: `outputs/wyniki_modeli.md` i `outputs/wyniki_eda.md`.

## Struktura projektu

Model i analiza:

- `src/modeling_common.py`: budowa zbioru, klasa „wysokie”, podział na lata, lista cech
- `src/train_models.py`: przygotowanie cech, dobór ustawień, uczenie, ocena, wykresy
- `src/statistical_analysis.py`, `src/eda_helpers.py`: analiza statystyczna

Przygotowanie danych:

- `src/download_data.py`, `src/clean_data.py`, `src/merge_data.py`
- `src/technology_map.py`: wybór firm Defense Tech po słowach kluczowych
- `src/country_iso.py`, `src/sipri_parse.py`, `src/nato_parse.py`, `src/funding_parse.py`

Wyniki: `outputs/charts/` (wykresy), `outputs/models/` (modele i `metrics.json`).

## Zakres danych

Modele i analiza korzystają z firm i rund z Crunchbase (do 2013 r.) oraz ze wskaźników SIPRI, World Bank i Eurostat. Wielkość całego rynku startupów liczona jest z Crunchbase i Y Combinator. Dane UCDP o konfliktach są tylko w analizie statystycznej. NATO i America Defense Tech są w połączonym zbiorze, ale nie są używane w analizie ani w modelach. Pominięto też kategorię „Other Defense Tech”, bo trafiały do niej przypadkowe firmy.

## Pobranie i przetworzenie danych

Folderu `data/` nie ma w repozytorium. Dane pobierają i przetwarzają trzy polecenia:

```bash
python main.py --step download   # pobranie do data/raw/
python main.py --step clean      # czyszczenie
python main.py --step merge      # połączenie w data/processed/final_dataset.csv
```

### Źródła danych

| Źródło | Strona / bezpośredni link | Licencja | Rozmiar | Ścieżka docelowa w `data/raw/` |
|---|---|---|---|---|
| **Crunchbase 2013 Snapshot** (`justinas/startup-investments`) | [Strona Kaggle](https://www.kaggle.com/datasets/justinas/startup-investments) · [ZIP](https://www.kaggle.com/api/v1/datasets/download/justinas/startup-investments) | CC BY 4.0 | ~115 MB ZIP / ~380 MB CSV | `data/raw/manual/kaggle_startup_investments/` |
| **Y Combinator Companies** (`sauravdas101/yc-companies`) | [Strona Kaggle](https://www.kaggle.com/datasets/sauravdas101/yc-companies) · [ZIP](https://www.kaggle.com/api/v1/datasets/download/sauravdas101/yc-companies) | CC0 | ~4,2 MB | `data/raw/yc/yc_companies.csv` |
| **America Defense Tech** | [Strona projektu](https://www.americadefensetech.com/about) · [CSV](https://www.americadefensetech.com/data/us-defense-tech-startups.csv) | CC BY 4.0 | ~33 KB | `data/raw/us_defense_tech_startups.csv` |
| **SIPRI Milex v1.2** (1949–2025) | [Baza SIPRI](https://www.sipri.org/databases/milex) · [XLSX](https://www.sipri.org/sites/default/files/SIPRI-Milex-data-1949-2025_v1.2.xlsx) | DOI `10.55163/CQGC9685` | ~0,9 MB | `data/raw/SIPRI-Milex-data-1949-2025_v1.2.xlsx` |
| **NATO Defence Expenditure** (2014–2026e) | [Strona NATO](https://www.nato.int/cps/en/natohq/topics_49198.htm) · [XLSX](https://www.nato.int/content/dam/nato/webready/documents/finance/def-exp-2026-en.xlsx) | Publiczne statystyki NATO | ~70 KB | `data/raw/nato/def-exp-2026-en.xlsx` |
| **UCDP GED 26.1** (1989–2025) | [UCDP Downloads](https://ucdp.uu.se/downloads/) · [ZIP](https://ucdp.uu.se/downloads/ged/ged261-csv.zip) | CC BY 4.0 | ~38 MB ZIP / ~261 MB CSV | `data/raw/ucdp/GEDEvent_v26_1.csv` |
| **Eurostat `rd_e_gerdreg`** | [Eurostat](https://ec.europa.eu/eurostat/databrowser/product/page/rd_e_gerdreg) · [SDMX CSV.GZ](https://ec.europa.eu/eurostat/api/dissemination/sdmx/2.1/data/rd_e_gerdreg?format=SDMX-CSV&compressed=true) | DOI `10.2908/RD_E_GERDREG` | ~2,1 MB | `data/raw/eurostat/rd_e_gerdreg.sdmx.csv.gz` |
| **World Bank Open Data API v2** (1960–2025) | [World Bank WDI](https://data.worldbank.org/) · API `v2` (`NY.GDP.MKTP.CD`, `NY.GDP.PCAP.CD`, `NY.GDP.MKTP.KD.ZG`, `SP.POP.TOTL`, `GB.XPD.RSDV.GD.ZS`) | CC BY 4.0 | ~0,9 MB | `data/raw/world_bank/world_bank_macro.csv` |

### Ręczne pobranie plików

Jeśli chcesz pobrać pliki bezpośrednio bez `--step download` (z wyjątkiem agregacji World Bank API, którą wykonuje moduł Pythona):

```bash
mkdir -p data/raw/manual/kaggle_startup_investments data/raw/yc data/raw/nato data/raw/ucdp data/raw/eurostat data/raw/world_bank

# 1. Crunchbase 2013 Snapshot (Kaggle)
curl -L -o data/raw/manual/kaggle_startup_investments.zip \
  "https://www.kaggle.com/api/v1/datasets/download/justinas/startup-investments"
unzip -o data/raw/manual/kaggle_startup_investments.zip -d data/raw/manual/kaggle_startup_investments

# 2. Y Combinator Companies (Kaggle)
curl -L -o data/raw/yc/yc-companies.zip \
  "https://www.kaggle.com/api/v1/datasets/download/sauravdas101/yc-companies"
unzip -o data/raw/yc/yc-companies.zip -d data/raw/yc

# 3. America Defense Tech
curl -L -o data/raw/us_defense_tech_startups.csv \
  "https://www.americadefensetech.com/data/us-defense-tech-startups.csv"

# 4. SIPRI Military Expenditure v1.2
curl -L -o data/raw/SIPRI-Milex-data-1949-2025_v1.2.xlsx \
  "https://www.sipri.org/sites/default/files/SIPRI-Milex-data-1949-2025_v1.2.xlsx"

# 5. NATO Defence Expenditure (2014–2026e)
curl -L -o data/raw/nato/def-exp-2026-en.xlsx \
  "https://www.nato.int/content/dam/nato/webready/documents/finance/def-exp-2026-en.xlsx"

# 6. UCDP GED 26.1
curl -L -o data/raw/ucdp/ged261-csv.zip \
  "https://ucdp.uu.se/downloads/ged/ged261-csv.zip"
unzip -o data/raw/ucdp/ged261-csv.zip -d data/raw/ucdp

# 7. Eurostat rd_e_gerdreg
curl -L -o data/raw/eurostat/rd_e_gerdreg.sdmx.csv.gz \
  "https://ec.europa.eu/eurostat/api/dissemination/sdmx/2.1/data/rd_e_gerdreg?format=SDMX-CSV&compressed=true"

# 8. World Bank WDI (pobiera i łączy 5 wskaźników do data/raw/world_bank/world_bank_macro.csv)
python main.py --step download
```
