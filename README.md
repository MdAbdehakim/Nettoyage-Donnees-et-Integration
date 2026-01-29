# Système de Traitement de Données

Une application Streamlit complète pour le nettoyage, l'analyse et la visualisation de données. Ce projet permet aux utilisateurs de charger des fichiers de données (CSV, Excel, JSON), de diagnostiquer la qualité des données et d'appliquer diverses transformations de nettoyage.

## Fonctionnalités

### 📊 Visualisation et Exploration
- **Statistiques descriptives** : Vue d'ensemble rapide des données.
- **Visualisations interactives** :
  - Histogrammes
  - Boîtes à moustaches (Box Plots)
  - Diagrammes en barres (Count Plots)
  - Nuages de points (Scatter Plots)
  - Cartes de chaleur de corrélation (Heatmaps)

### 🧹 Nettoyage de Données
Le système suggère automatiquement des stratégies de nettoyage et offre des options manuelles :
- **Gestion des valeurs manquantes** :
  - Imputation par moyenne, médiane, mode
  - K-Nearest Neighbors (KNN)
  - Imputation itérative (Random Forest)
  - Remplissage avant/arrière (Forward/Backward fill)
- **Traitement des valeurs aberrantes (Outliers)** : Méthode IQR paramétrable.
- **Normalisation** : Mise à l'échelle Min-Max des colonnes numériques.
- **Encodage** : One-Hot Encoding et Label Encoding pour les variables catégyrielles.
- **Gestion des dates** : Conversion automatique vers le format datetime.
- **Nettoyage de texte** : Suppression des espaces superflus.

## Installation

1. Clonez ce dépôt :
   ```bash
   git clone https://github.com/MdAbdehakim/Syst-me-Multi-Agent-pour-la-Gestion-des-Ressources-dans-un-Environnement-Big-Data.git
   ```
2. Installez les dépendances requises :
   ```bash
   pip install streamlit pandas seaborn matplotlib scikit-learn chardet openpyxl
   ```

## Utilisation

Pour lancer l'application :

```bash
streamlit run nettoyage.py
```

L'application s'ouvrira dans votre navigateur par défaut (généralement à l'adresse `http://localhost:8501`).

## Structure du Projet

- `nettoyage.py` : Le code source principal de l'application Streamlit.
- `NettoyageP.pptx` : Présentation du projet.
- `document_NettoyageD.pdf` : Documentation détaillée.
