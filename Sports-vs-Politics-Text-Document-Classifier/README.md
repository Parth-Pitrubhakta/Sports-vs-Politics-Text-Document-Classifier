# Sport vs. Politics Text Classifier 🏏⚖️

## 📌 Project Overview
This project implements a Machine Learning system to classify news articles into two categories: **Sport** or **Politics**. 

To ensure robust performance, we compared **11 different algorithms**, ranging from simple Probabilistic models (Naive Bayes) to Ensemble methods (Random Forest) and Deep Learning (MLP). The system was built using **Object-Oriented Programming (OOP)** principles for modularity and scalability.

## 📂 Dataset
* **Source:** BBC News Dataset.
* **Classes:** Binary Classification (`Sport` vs `Politics`).
* **Preprocessing:**
  * **Leakage Prevention:** Aggressive removal of "giveaway" words (e.g., "sport", "politics", "BBC") that appeared in headers.
  * **Vectorization:** TF-IDF (Term Frequency-Inverse Document Frequency) with Bigrams.
  * **Validation:** 5-Fold Cross-Validation to ensure statistical significance.

## 📊 Model Performance
After strict data cleaning, we found that Sport and Politics are linearly separable topics in this dataset.

| Model | Mean Accuracy (5-Fold CV) |
| :--- | :--- |
| **Naive Bayes** | **~100.0%** |
| **Logistic Regression** | **~100.0%** |
| **SVM (Linear)** | **~100.0%** |
| **Random Forest** | ~98.5% |
| **Decision Tree** | ~95.2% |

> **Key Insight:** Linear models outperformed complex tree-based models because the semantic vocabularies of the two topics (e.g., "election" vs. "match") have almost zero overlap in high-dimensional vector space.

## 🚀 How to Run
1. **Clone the repository:**
   ```bash
   git clone [https://github.com/YOUR_USERNAME/Sports-vs-Politics-Classifier.git](https://github.com/YOUR_USERNAME/Sports-vs-Politics-Classifier.git)
   cd Sports-vs-Politics-Classifier

2. **Install dependencies:**
    ```bash
    pip install -r requirements.txt

2. **Run the classifier::**
    ```bash
    python src/classifier.py


## 🛠 Tech Stack
    Language: Python 3.x

    Libraries: Scikit-learn, Pandas, NumPy, Matplotlib, Seaborn

    Structure: OOP (Classes for Data Loading, Preprocessing, and Evaluation)


