🇵🇱 **Polski** | 🇬🇧 [English](README.en.md)

# 🧠 Sieci neuronowe — projekty

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white) ![TensorFlow](https://img.shields.io/badge/TensorFlow-FF6F00?logo=tensorflow&logoColor=white) ![Keras](https://img.shields.io/badge/Keras-D00000?logo=keras&logoColor=white) ![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white)

> 🎓 Projekty z przedmiotu **Podstawy sieci neuronowych** (Politechnika Wrocławska)

Dwa projekty klasyfikacji binarnej, zrobione w parze: Franciszek Pora i [Jakub Konieczko](https://github.com/kvb1x). Jakub zajmował się głównie siecią płytką.

## 🗂️ Co jest w środku

| Folder | Temat |
|---|---|
| `Siec_gleboka` | **Sieć konwolucyjna** odróżniająca prawdziwe zdjęcia od obrazów wygenerowanych przez AI (zbiór CIFAKE). Porównanie z siecią płytką, drzewem i naiwnym Bayesem, **Grad-CAM**, odporność na kompresję JPEG |
| `Siec_plytka` | **Płytka sieć MLP** na danych tabelarycznych: czy firmy Defense Tech z danego regionu i technologii dostaną wysokie finansowanie. Analiza statystyczna i porównanie z drzewem i naiwnym Bayesem |

## 📦 Dane

Zbiorów danych nie ma w repozytorium:

- `Siec_gleboka`: pobierz [CIFAKE z Kaggle](https://www.kaggle.com/datasets/birdy654/cifake-real-and-ai-generated-synthetic-images) i rozpakuj do `Siec_gleboka/CIFAKE` (foldery `train` i `test`),
- `Siec_plytka`: opis źródeł i pobierania jest w [README projektu](Siec_plytka/README.md).

## 🚀 Uruchomienie

```bash
cd Siec_gleboka                  # albo Siec_plytka
python -m venv .venv
.venv\Scripts\activate           # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

Potem otwórz notatnik (`Siec_gleboka/main.ipynb` lub `Siec_plytka/notebooks/projekt.ipynb`), wybierz kernel z `.venv` i uruchom wszystkie komórki. Nauczone sieci CNN są w repozytorium, więc większość modeli wczytuje się z dysku.
