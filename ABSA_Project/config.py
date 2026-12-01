# All the settings of the project live in this file, so every experiment can be repeated exactly.

import os
# Fixed random seed so the results are the same every run.
SEED = 42
# Folders for the data, the results and the saved models.
PROJECT_DIR = os.environ.get("ABSA_PROJECT_DIR", os.getcwd())
DATA_DIR    = os.environ.get("ABSA_DATA_DIR", "/content/data")
EXTRACT_DIR = os.path.join(DATA_DIR, "_extracted")
RESULTS_DIR = os.path.join(PROJECT_DIR, "results")
MODELS_DIR  = os.path.join(PROJECT_DIR, "models")

# Names of the dataset files we look for inside the zips.
FILES = {
    "laptop_train":     "Laptop_Train_v2.csv",
    "laptop_trial":     "laptops-trial.csv",
    "rest_train":       "Restaurants_Train_v2.csv",
    "rest_trial":       "restaurants-trial.csv",
    "amazon":           "amazon_review.csv",
    "earphones":        "AllProductReviews.csv",
    "customer":         "Customer_Sentiment.csv",
    "cross_domain":     "Cross_Domain_Dataset.csv",
}

# The three sentiment classes, always kept in this order.
LABELS = ["negative", "neutral", "positive"]
LABEL2ID = {l: i for i, l in enumerate(LABELS)}

# Data split: 20 percent of the sentences are kept aside for testing.
TEST_SIZE = 0.20
# Model selection score is 90 percent accuracy and 10 percent macro F1.
SELECT_ACC_WEIGHT = 0.9
# Number of cross validation folds used to pick the best settings.
CV_FOLDS  = 3
# How many different random 80/20 splits we repeat the experiment on.
N_SPLITS  = 3

# Words that signal a negation.
NEGATION_LEXICON = {
    "not", "n't", "no", "never", "nothing", "nobody", "none", "neither", "nor",
    "without", "hardly", "barely", "scarcely", "cannot", "nowhere", "nt",
}
# Improved negation: a cue only affects the next 4 words on its right.
NEG_WINDOW = 4
# Extra cue words such as unable and fails.
NEG_EXTENDED_CUES = {"unable", "fail", "fails", "failed", "rarely", "seldom"}
# Phrases like not only and not just are not real negations.
NEG_IDIOM_NEXT = {"only", "just", "merely"}
# Phrases like couldn't be happier are praise, not negation.
NEG_INTENSIFIERS = {"happier", "higher", "better", "enough", "more", "praise"}
# A negation never reaches across these words.
CLAUSE_BREAK_WORDS = {"but", "however", "although", "though", "yet", "while",
                      "whereas", "except"}
# It also stops at these punctuation marks.
CLAUSE_BREAK_PUNCT = {",", ";", ":", ".", "!", "?", "(", ")", "--", "-"}

# Graph settings: we keep the words within 2 steps of the aspect.
GRAPH_RADIUS   = 2
# Word types that are allowed to be opinion words.
OPINION_POS    = {"ADJ", "ADV", "VERB", "NOUN"}
# Number of Weisfeiler Lehman rounds used to turn a graph into numbers.
WL_ITERATIONS  = 2

# Settings for the word and character text features.
WORD_NGRAM  = (1, 2)
CHAR_NGRAM  = (2, 5)
CHAR_MIN_DF = 2

# Values of the SVM penalty C that we try during model selection.
C_GRID         = [1, 3, 10]
C_GRID_SAMKL   = [1, 3]
# A sample gate is a small weight per sample and view. It never goes below this value.
GATE_FLOOR     = 0.3
# Settings of the adaptive weighting loop.
SAMKL_MAX_ITER = 10
SAMKL_ETA      = 0.2
SAMKL_EPS      = 1e-4
# Kernel combinations that a sample is allowed to switch between.
PATTERNS = [(1, 1, 1), (0, 1, 1), (1, 0, 1), (1, 1, 0)]
# The three views: words, characters and graph.
KERNEL_NAMES = ["word", "char", "graph"]

# Weights and Biases experiment tracking.
USE_WANDB     = True
WANDB_PROJECT = "ABSA-SAMKL"
WANDB_ENTITY  = None
WANDB_MODE    = "online"
