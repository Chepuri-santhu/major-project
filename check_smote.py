import pandas as pd
from imblearn.over_sampling import SMOTE
import pickle

# Wait, instead of rewriting train_model.py, I will just run a small chunk
import warnings
warnings.filterwarnings('ignore')

from train_model import train_and_save_model
# Actually I'll just change the try-except block in train_model.py and see what happened.
