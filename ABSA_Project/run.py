# Run the whole project from the command line (outside Colab).
# Usage:  python run.py --data ../data --splits 3
import argparse, os, sys

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="../data", help="folder with the dataset zips and csv files")
ap.add_argument("--splits", type=int, default=3, help="number of random 80/20 splits (1 = quick test)")
ap.add_argument("--wandb", default="offline", choices=["online", "offline"], help="Weights and Biases mode")
a = ap.parse_args()

here = os.path.dirname(os.path.abspath(__file__))
os.environ["ABSA_PROJECT_DIR"] = here
os.environ["ABSA_DATA_DIR"] = os.path.abspath(a.data)
sys.path.insert(0, here)
os.chdir(here)

import config
config.WANDB_MODE = a.wandb
import main
main.run_all(n_splits=a.splits, show=False)
