# Détection de la Cyber-violence

Ce projet analyse des messages textuels pour détecter automatiquement la toxicité. Il compare plusieurs stratégies de gestion du déséquilibre de classe (*Imbalanced Data*).

##  Résumé du projet
Le projet suit les étapes suivantes :
* **Prétraitement** : Nettoyage des textes, vectorisation TF-IDF et réduction de dimensionnalité via SVD (100 composantes).
* **Modélisation** : Comparaison de la Régression Logistique avec quatre méthodes de sampling (Original, Oversampling, Undersampling, et Surreprésentation).
* **Analyse exploratoire** : Visualisation par clustering K-Means, pour confirmer que cette méthode n'est pas la plus adaptée.
* **Évaluation** : Test de robustesse sur un jeu de données "Random" pour simuler des conditions réelles.

## Contenu du dépôt
* `ML_projet.ipynb` : Le notebook contenant toute la démarche et les graphiques de performance.
* `utils_perso.py` : Module contenant les fonctions de calcul, finalement une seule nécessaire pour ce projet.

## Source des données
Le jeu de données provient de Kaggle :
**[Cyberbullying Dataset](https://www.kaggle.com/datasets/saurabhshahane/cyberbullying-dataset)**
De Saurabh Shahane
* **Description** : Cyberbullying Data from Various Sources.

## Résultats Clés
Analyse de la **Précision**, du **Rappel** et du **F1-Score** pour identifier le modèle offrant le meilleur compromis entre détection et fausses alertes.
Extraction des 10 mots les plus indicateurs de toxicité pour valider la logique du modèle.
Le clustering K-Means a donné un **score de Silhouette de 0.18**, ce qui indique que les messages toxiques et sains sont très entremêlés. Cela justifie l'utilisation de modèles supervisés et de techniques d'échantillonnage pour séparer les classes.
