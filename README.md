# AI Algorithm Explorer — Lab 12

**Echipa DLG** — Homiuc Daniel · Cozma Lavinia · Murgu Georgiana  
Inteligență Artificială · FIESC · USV Suceava · 2024–2025

---

## Structura proiectului

```
aplicatie_ia/
├── app.py              ← Streamlit GUI (TSP + NLP)
├── tsp/src/            ← BKT, NN, HC, SA, GA pe TSP
├── nlp/src/            ← Clasificare text 3 dataset-uri
├── nlp/data/           ← SMSSpamCollection, ag_news.csv, aclImdb/
└── README.md
```

---

## Instalare

```bash
pip install streamlit scikit-learn seaborn pandas simpleai simanneal pygad
```

---

## Rulare aplicație GUI (TSP + NLP)

```bash
cd aplicatie_ia
streamlit run app.py
```

Se deschide automat la `http://localhost:8501`

---

## Rulare TSP (linie de comandă)

```bash
cd tsp
.venv\Scripts\activate
cd src
python main.py
python main.py --benchmark
python main.py --ga-study
```

---

## Rulare NLP (linie de comandă)

```bash
cd nlp
.venv\Scripts\activate
cd src
python nlp_classification.py
python nlp_classification.py --dataset sms
python nlp_classification.py --dataset agnews
python nlp_classification.py --dataset imdb
```

---

## Algoritmi implementați

**TSP:** Backtracking · Nearest Neighbour · Hill Climbing · Simulated Annealing · Genetic Algorithm

**NLP:** Naive Bayes · LinearSVC · Logistic Regression · Random Forest  
**Dataset-uri:** SMS Spam · AG News · IMDb Sentiment