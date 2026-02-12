import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
import warnings

# Scikit-learn Imports
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import Pipeline

# --- MODELS ---
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression, RidgeClassifier, SGDClassifier
from sklearn.svm import SVC, LinearSVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, AdaBoostClassifier
from sklearn.neural_network import MLPClassifier

# Suppress warnings
warnings.filterwarnings("ignore")

class DataLoader:
    """Handles loading raw data from the filesystem."""
    
    def __init__(self, filename='bbc_sport_politics_only.csv'):
        self.filename = filename
        self.script_dir = os.path.dirname(os.path.abspath(__file__))
        self.file_path = os.path.join(self.script_dir, '..', 'data', self.filename)

    def load(self):
        """Loads the CSV file and returns a raw DataFrame."""
        try:
            # Try tab-separated first (common for BBC dataset)
            df = pd.read_csv(self.file_path, sep='\t')
            if df.shape[1] < 2:
                df = pd.read_csv(self.file_path)
            
            print(f"Data Loaded Successfully from: {self.filename}")
            print(f"Initial Columns: {df.columns.tolist()}")
            return df
        except FileNotFoundError:
            print(f"Error: Could not find file at {self.file_path}")
            print("Please ensure the CSV file is in the 'data/' folder.")
            exit()

class Preprocessor:
    """Handles data cleaning, text processing, and feature preparation."""
    
    def __init__(self, df):
        self.df = df
        self.text_col = None
        
    def _standardize_columns(self):
        """Converts columns to lowercase and identifies the text column."""
        self.df.columns = [c.lower() for c in self.df.columns]
        
        if 'content' in self.df.columns:
            self.text_col = 'content'
        elif 'text' in self.df.columns:
            self.text_col = 'text'
        else:
            raise ValueError("Could not find 'content' or 'text' column.")

    def _remove_leakage(self, text):
        """Removes giveaway words that cause data leakage."""
        text = str(text).lower()
        # Words that might reveal the category too easily
        leakage_words = ['sport', 'politics', 'bbc', 'category', 'page', 'uk', 'news']
        for word in leakage_words:
            text = text.replace(word, '')
        return text

    def process(self):
        """Executes the full cleaning pipeline and returns X, y."""
        self._standardize_columns()
        
        # Filter for relevant categories
        df_filtered = self.df[self.df['category'].isin(['sport', 'politics'])].copy()
        
        # Combine Title + Content if available
        if 'title' in df_filtered.columns:
            df_filtered['final_text'] = df_filtered['title'] + " " + df_filtered[self.text_col]
        else:
            df_filtered['final_text'] = df_filtered[self.text_col]
            
        # Clean text
        print("Cleaning text to remove data leakage...")
        df_filtered['final_text'] = df_filtered['final_text'].apply(self._remove_leakage)
        
        print(f"Final Class Balance:\n{df_filtered['category'].value_counts()}")
        
        return df_filtered['final_text'], df_filtered['category']

class ModelEvaluator:
    """Handles model definition, training, cross-validation, and visualization."""
    
    def __init__(self, X, y):
        self.X = X
        self.y = y
        self.results_mean = {}
        self.results_std = {}
        self.models = self._get_models()

    def _get_models(self):
        """Defines the dictionary of models to evaluate."""
        return {
            "Naive Bayes": MultinomialNB(),
            "Logistic Regression": LogisticRegression(max_iter=1000),
            "Ridge Classifier": RidgeClassifier(),
            "Passive Aggressive": SGDClassifier(loss='hinge', max_iter=1000),
            "SVM (Linear)": SVC(kernel='linear'),
            "Linear SVC": LinearSVC(dual='auto', max_iter=1000),
            "K-Nearest Neighbors": KNeighborsClassifier(n_neighbors=5),
            "Decision Tree": DecisionTreeClassifier(max_depth=20),
            "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
            "Gradient Boosting": GradientBoostingClassifier(n_estimators=100, random_state=42),
            "AdaBoost": AdaBoostClassifier(n_estimators=100, random_state=42),
            "MLP (Neural Net)": MLPClassifier(hidden_layer_sizes=(100,), max_iter=500, random_state=42)
        }

    def evaluate_all(self, cv_folds=5):
        """Runs cross-validation for all models."""
        print("\n" + "="*60)
        print(f"          {cv_folds}-FOLD CROSS-VALIDATION RESULTS          ")
        print("="*60)
        print(f"{'Model Name':<25} | {'Mean Acc.':<10} | {'Standard Dev.'}")
        print("-" * 60)

        for name, model in self.models.items():
            pipeline = Pipeline([
                ('tfidf', TfidfVectorizer(stop_words='english', ngram_range=(1, 2))),
                ('clf', model)
            ])
            
            try:
                scores = cross_val_score(pipeline, self.X, self.y, cv=cv_folds, scoring='accuracy')
                self.results_mean[name] = scores.mean()
                self.results_std[name] = scores.std()
                print(f"{name:<25} | {scores.mean():.2%}     | +/- {scores.std():.2%}")
            except Exception as e:
                print(f"Could not run {name}: {e}")

    def plot_results(self):
        """Generates and displays the performance comparison chart."""
        if not self.results_mean:
            print("No results to plot. Run evaluate_all() first.")
            return

        sorted_items = sorted(self.results_mean.items(), key=lambda item: item[1])
        names = [k for k, v in sorted_items]
        means = [v for k, v in sorted_items]
        stds = [self.results_std[k] for k in names]

        plt.figure(figsize=(12, 8))
        bars = plt.barh(names, means, xerr=stds, capsize=5, color=sns.color_palette("viridis", len(names)))

        for bar in bars:
            width = bar.get_width()
            plt.text(width + 0.005, bar.get_y() + bar.get_height()/2, 
                     f"{width:.1%}", ha='left', va='center', fontweight='bold')

        plt.xlim(0.8, 1.05)
        plt.title('Model Comparison: Sport vs Politics (OOP Implementation)', fontsize=16)
        plt.xlabel('Mean Accuracy (5-Fold CV)', fontsize=12)
        plt.grid(axis='x', linestyle='--', alpha=0.5)
        plt.tight_layout()
        plt.show()
        
        best = max(self.results_mean, key=self.results_mean.get)
        print(f"\nWINNER: {best} with {self.results_mean[best]:.2%} accuracy")

# ---------------------------------------------------------
# MAIN EXECUTION BLOCK
# ---------------------------------------------------------
if __name__ == "__main__":
    # 1. Load Data
    loader = DataLoader('bbc_sport_politics_only.csv')
    raw_df = loader.load()

    # 2. Preprocess Data
    processor = Preprocessor(raw_df)
    X, y = processor.process()

    # 3. Evaluate Models
    evaluator = ModelEvaluator(X, y)
    evaluator.evaluate_all()
    evaluator.plot_results()