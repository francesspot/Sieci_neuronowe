🇵🇱 [Polski](README.md) | 🇬🇧 **English**

# 🧠 Neural networks — projects

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white) ![TensorFlow](https://img.shields.io/badge/TensorFlow-FF6F00?logo=tensorflow&logoColor=white) ![Keras](https://img.shields.io/badge/Keras-D00000?logo=keras&logoColor=white) ![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white)

> 🎓 Projects for the course **Podstawy sieci neuronowych** (Introduction to Neural Networks, Wrocław University of Science and Technology)

Two binary classification projects made in a pair: Franciszek Pora and [Jakub Konieczko](https://github.com/kvb1x). Jakub worked mainly on the shallow network. The notebooks are in Polish.

## 🗂️ What's inside

| Folder | Topic |
|---|---|
| `Siec_gleboka` | **Convolutional network** that tells real photos from AI-generated images (CIFAKE dataset). Compared with a shallow network, a decision tree and naive Bayes; **Grad-CAM**; robustness to JPEG compression |
| `Siec_plytka` | **Shallow MLP** on tabular data: will Defense Tech companies from a given region and technology receive high funding. Statistical analysis and comparison with a decision tree and naive Bayes |

## 📦 Data

The datasets are not in the repository:

- `Siec_gleboka`: download [CIFAKE from Kaggle](https://www.kaggle.com/datasets/birdy654/cifake-real-and-ai-generated-synthetic-images) and unpack it to `Siec_gleboka/CIFAKE` (folders `train` and `test`),
- `Siec_plytka`: sources and download steps are in the [project README](Siec_plytka/README.md) (in Polish).

## 🚀 Running

```bash
cd Siec_gleboka                  # or Siec_plytka
python -m venv .venv
.venv\Scripts\activate           # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

Then open the notebook (`Siec_gleboka/main.ipynb` or `Siec_plytka/notebooks/projekt.ipynb`), pick the `.venv` kernel and run all cells. The trained CNNs are in the repository, so most models are loaded from disk.
