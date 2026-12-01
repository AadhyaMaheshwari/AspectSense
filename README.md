# Negation-Aware Heterogeneous Aspect Graphs with Adaptive Multi-Kernel SVM (SAMKL+) for Aspect-Based Sentiment Analysis

Group 23, Department of Electronics and Communication Engineering
Aadhya Maheshwari (1024150212), Pranjal (1024150208)

This project classifies the sentiment (negative, neutral, positive) of each aspect term in a review sentence. For every aspect it builds a small graph with typed nodes (aspect, opinion, negation, other) in which opinion words inside a negation scope are flipped. Three views of the instance (word TF-IDF, character TF-IDF and a Weisfeiler-Lehman graph kernel) are combined by SAMKL+, a multi-kernel SVM with soft, label-free sample gates.

## Pipeline

1. Preprocess and parse the text with spaCy (`preprocessing.py`)
2. Find aspect and opinion words with the Hu and Liu lexicon (`aspect_extraction.py`)
3. Detect negation cues and their scope, a window of 4 tokens (`negation_detection.py`)
4. Build the aspect graph, ego graph of radius 2 (`graph_construction.py`)
5. Create the word, character and graph views (`feature_extraction.py`)
6. Compute one normalised kernel per view (`kernel_generation.py`)
7. Combine the kernels with SAMKL+ soft gates and train the SVM (`adaptive_mkl.py`)
8. Compare with baselines, run the ablation study, the representation ladder and the transfer tests (`svm_classifier.py`, `training.py`, `evaluation.py`, `main.py`)

## Repository layout

```
ABSA_Project/
  config.py              settings (seed, file names, negation words, graph size)
  data_loader.py         loads and unifies the six data sources
  preprocessing.py       cleaning and spaCy parsing
  aspect_extraction.py   aspect and opinion words
  negation_detection.py  negation cues and scope
  graph_construction.py  heterogeneous aspect graph
  feature_extraction.py  word, character and graph views
  kernel_generation.py   normalised linear kernels
  adaptive_mkl.py        SAMKL+ (soft sample gates, kernel weight update)
  svm_classifier.py      baseline classifiers
  training.py            model selection by cross-validation, ablation
  evaluation.py          accuracy, precision, recall, macro-F1
  visualization.py       figures
  utils.py               helpers and Weights and Biases logger
  main.py                run_all() and the AspectSentimentPredictor
  run.py                 command-line entry point
notebook/DS_G23_final.ipynb   Colab notebook that writes and runs all of the above
requirements.txt
```

## Data

The datasets are not included in this repository. Put the following files (or the zip archives that contain them) in one folder:

| Data | File |
|---|---|
| SemEval-2014 Task 4 Laptop | `Laptop_Train_v2.csv`, `laptops-trial.csv` |
| SemEval-2014 Task 4 Restaurant | `Restaurants_Train_v2.csv`, `restaurants-trial.csv` |
| Cross-domain sentiment | `Cross_Domain_Dataset.csv` |
| Customer sentiment | `Customer_Sentiment.csv` |
| Amazon reviews | `amazon_review.csv` |
| Earphones reviews (Kaggle AllProductReviews) | `AllProductReviews.csv` |

The Amazon and earphones labels are weak labels derived from star ratings.

## How to run

Colab: open `notebook/DS_G23_final.ipynb`, upload the data files, and run all cells.

Local:

```bash
pip install -r requirements.txt
python -m spacy download en_core_web_sm
python -c "import nltk; nltk.download('opinion_lexicon')"
cd ABSA_Project
python run.py --data ../data --splits 3      # use --splits 1 for a quick test
```

Results tables and figures are written to `ABSA_Project/results/`. Three splits take about 35 to 45 minutes on a Colab CPU.

## Evaluation setup

Stratified 80/20 split by sentence, seeds 42, 43 and 44, mean reported. All settings are chosen by 3-fold cross-validation on the training part only, with the score 0.9 x accuracy + 0.1 x macro-F1.

## Results (mean of 3 splits, SemEval-2014)

| Domain | SAMKL+ accuracy |
|---|---|
| Laptop | 0.705 |
| Restaurant | 0.739 |

Gains come mainly from the negation-aware representation. Inside one domain the adaptive weighting performs about the same as fixed equal weights.
