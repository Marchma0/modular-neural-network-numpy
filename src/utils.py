from sklearn.model_selection import train_test_split
from sklearn.datasets import make_classification

import numpy as np


def generate_training_data(num_samples=100):
    """
    Génère aléatoirement des données d'entraînement linéaires pour tester une régression linéaire.

    Args:
        num_samples (int): Nombre d'échantillons à générer.

    Returns:
        tuple: x_train (numpy.ndarray), y_train (numpy.ndarray)
    """
    x_train = np.random.uniform(0, 10, size=(num_samples, 1))
    
    y_train = 5 * x_train + 2 + np.random.normal(0, 1, size=(num_samples, 1))
    
    return x_train, y_train



def generate_binary_classification_data(n_samples=500, n_features=2, test_split=0.2, random_state=42):
    """
    Génère des données pour un problème de classification binaire.
    
    Args:
        n_samples (int): nombre total d’échantillons (train + test)
        n_features (int): nombre de features (entrées)
        test_split (float): pourcentage de données à garder pour le test
        random_state (int): graine aléatoire pour la reproductibilité

    Returns:
        X_train, y_train, X_test, y_test : données de training et test
    """
    # Générer des données linéairement séparables
    X, y = make_classification(n_samples=n_samples,
                               n_features=n_features,
                               n_redundant=0,
                               n_informative=n_features,
                               n_clusters_per_class=1,
                               flip_y=0.05,
                               class_sep=1.5,
                               random_state=random_state)
    
    # Redimensionner y pour avoir shape (n, 1)
    y = y.reshape(-1, 1).astype(np.float32)

    # Séparer en train/test
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_split, random_state=random_state)
    
    return X_train, y_train, X_test, y_test
