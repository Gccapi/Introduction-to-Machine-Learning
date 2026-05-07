import sys
import utils_perso
import pandas as pd
import re
import matplotlib.pyplot as plt
import matplotlib as mpl
import seaborn as sns
import string
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import LabelEncoder
from sklearn.utils import resample
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, silhouette_score
from sklearn.decomposition import TruncatedSVD, PCA
from sklearn.cluster import KMeans
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
from sklearn.metrics import classification_report
from matplotlib import pyplot
from matplotlib.animation import FuncAnimation


sys.path.append('..')

def train_and_eval(data, nom_test):
    # Séparation Train/Test
    X_train, X_test, y_train, y_test = train_test_split(
        data['Text'], data['oh_label'], test_size=0.2, random_state=42, stratify=data['oh_label'])
    
    # bloc TF-IDF
    tfidf = TfidfVectorizer(max_features=5000, stop_words='english')
    X_train_tfidf = tfidf.fit_transform(X_train)
    X_test_tfidf = tfidf.transform(X_test)
    
    # bloc Logistic Regression
    logreg = LogisticRegression(max_iter=1000, class_weight='balanced')
    logreg.fit(X_train_tfidf, y_train)
    y_pred = logreg.predict(X_test_tfidf)
    
    # Calcul des scores 
    scores = {
        'Approche': nom_test,
        'Accuracy': accuracy_score(y_test, y_pred),
        'Precision': precision_score(y_test, y_pred, zero_division = 0),
        'Recall': recall_score(y_test, y_pred, zero_division = 0),
        'F1-Score': f1_score(y_test, y_pred, zero_division = 0)
    }
    cm = confusion_matrix(y_test, y_pred)
    return scores, cm, tfidf, logreg


