# Projet MNIST - Reconnaissance de Chiffres Manuscrits
# Intelligence Artificielle Embarquée sur Raspberry Pi

## 📋 Description du Projet

Ce projet vise à développer une application d'intelligence artificielle embarquée capable de reconnaître des chiffres manuscrits (0-9) en temps réel sur Raspberry Pi 5. Le projet couvre l'ensemble de la chaîne : de l'entraînement de modèles en Python jusqu'au déploiement d'un moteur d'inférence optimisé en C.

**Objectifs pédagogiques :**
- Maîtriser l'environnement Docker pour le développement reproductible
- Concevoir et entraîner des réseaux MLP et CNN
- Comparer les performances des architectures
- Implémenter un moteur d'inférence en C pour systèmes embarqués
- Développer une application temps réel avec caméra

## 🏗️ Structure du Projet

```
projet_mnist/
├── README.md                    # Ce fichier
├── docker/                      # Configuration Docker
│   ├── Dockerfile
│   ├── docker-compose.yml
│   └── student.sh              # Script de lancement
├── training/                    # Scripts Python d'entraînement
│   ├── explore_mnist.py        # Exploration du dataset
│   ├── train_mlp.py            # Entraînement MLP
│   ├── train_cnn.py            # Entraînement CNN
│   ├── compare_models.py       # Comparaison MLP vs CNN
│   └── export_weights.py       # Export des poids vers C
├── models/                      # Modèles entraînés et poids
│   ├── mlp_model.pth
│   ├── cnn_model.pth
│   └── *_weights.txt           # Poids au format texte
├── inference_c/                 # Moteur d'inférence en C
│   ├── neural_network.h        # Interface du réseau
│   ├── neural_network.c        # Implémentation
│   ├── main.c                  # Programme principal
│   └── Makefile                # Compilation
├── utils/                       # Utilitaires
│   └── preprocess_images.py    # Prétraitement d'images
├── data/                        # Données
│   └── custom_digits/          # Chiffres manuscrits personnels
└── docs/                        # Documentation et graphiques
```

## 🚀 Installation et Utilisation

### Prérequis

- **Pour l'entraînement :** Docker installé sur votre machine
- **Pour le déploiement :** Raspberry Pi 5 avec Raspberry Pi OS 64-bit
- Python 3.10+, PyTorch/TensorFlow
- Compilateur C (gcc)

### Étape 1 : Configuration de l'environnement Docker

```bash
cd docker
docker-compose up -d --build
./student.sh  # Accéder au conteneur
```

### Étape 2 : Exploration du dataset MNIST

```bash
cd /workspace/training
python3 explore_mnist.py
```

Ce script :
- Télécharge automatiquement MNIST
- Affiche des échantillons
- Analyse la distribution des classes
- Calcule les statistiques sur les pixels

### Étape 3 : Entraînement des modèles

**Entraîner le MLP :**
```bash
python3 train_mlp.py
```

**Entraîner le CNN :**
```bash
python3 train_cnn.py
```

Les deux scripts entraînent les modèles avec et sans augmentation de données et sauvegardent :
- Les modèles (.pth)
- Les historiques d'entraînement (.json)
- Les visualisations (courbes, matrices de confusion)

### Étape 4 : Comparaison des modèles

```bash
python3 compare_models.py
```

Génère un rapport comparatif détaillé :
- Précision, temps d'entraînement, nombre de paramètres
- Graphiques comparatifs
- Recommandations

### Étape 5 : Export des poids

```bash
python3 export_weights.py
```

Exporte les poids au format texte lisible en C.

### Étape 6 : Compilation du moteur d'inférence C

Sur votre machine ou Raspberry Pi :

```bash
cd inference_c
make
```

**Options disponibles :**
- `make all` : Compilation standard
- `make clean` : Nettoyage
- `make test` : Tests
- `make benchmark` : Benchmark de performance

### Étape 7 : Test d'inférence

```bash
./bin/mnist_inference ../models/mlp_model_weights.txt test_image.txt
```

## 📊 Résultats Attendus

| Métrique | MLP | CNN | Critère |
|----------|-----|-----|---------|
| Précision MNIST | >95% | >97% | Excellent: >97% / >99% |
| Précision custom | >60% | >70% | Excellent: >80% / >85% |
| Temps inférence C | <50ms | <100ms | Excellent: <20ms / <40ms |
| Paramètres | ~200K | ~500K | Plus léger = mieux |

## 🔧 Prétraitement des Images Personnalisées

Pour créer votre propre dataset de chiffres manuscrits :

1. Dessinez des chiffres avec Paint (fond blanc, trait noir)
2. Sauvegardez dans `data/custom_digits/raw/`
3. Prétraitez avec :

```bash
cd utils
python3 preprocess_images.py
```

Le script convertit vos images au format MNIST (28×28, niveaux de gris, normalisées).

## 🎯 Séances de Travail

### Séance 1 : Prise en main
- Connexion à la Raspberry Pi
- Test de la caméra
- Exploration du dataset MNIST
- Création de la base de données personnelle

### Séance 2 : Entraînement
- Implémentation et entraînement MLP
- Implémentation et entraînement CNN
- Comparaison des performances
- Data augmentation

### Séance 3 : Export et Inférence C
- Export des poids
- Implémentation du forward pass en C
- Tests et validation
- Benchmark de performance

### Séance 4 : Application Temps Réel
- Intégration avec la caméra
- Application complète
- Tests avec chiffres manuscrits
- Optimisations

## 📝 Livrables

1. **Rapport technique (PDF, 15-25 pages)** comprenant :
   - Analyse du problème
   - Architecture des modèles
   - Comparaison MLP vs CNN
   - Implémentation C
   - Résultats expérimentaux
   - Guide de déploiement

2. **Code source** : dépôt organisé et documenté

3. **Démonstration** : application fonctionnelle sur Raspberry Pi

## 🛠️ Commandes Utiles

### Docker
```bash
docker-compose up -d          # Démarrer
docker-compose down           # Arrêter
./student.sh                  # Accéder au conteneur
```

### Raspberry Pi
```bash
# Connexion SSH
ssh votre_login@IP_RASPBERRY

# Transfert de fichiers
scp -r inference_c/ votre_login@IP_RASPBERRY:~/projet/

# Test caméra
rpicam-hello --list-cameras
rpicam-still -o test.jpg
```

### Compilation C
```bash
make                  # Compiler
make clean           # Nettoyer
make test            # Tester
make benchmark       # Benchmark
```

## 📚 Ressources

- **MNIST Dataset:** http://yann.lecun.com/exdb/mnist/
- **PyTorch Documentation:** https://pytorch.org/docs/
- **Raspberry Pi Documentation:** https://www.raspberrypi.com/documentation/
- **OpenCV Tutorial:** https://docs.opencv.org/4.x/

## 🐛 Dépannage

### Problème Docker
```bash
docker-compose down
docker-compose up -d --build
```

### Problème de compilation C
```bash
make clean
make
```

### Erreur de chargement des poids
Vérifiez que :
- Le fichier de poids existe
- Le format du fichier est correct
- L'architecture du réseau correspond

## 👥 Auteurs

**Formation TSI - INP ENSEIRB-MATMECA**  
Module : IA Embarquée  
Année 2025-2026

## 📄 Licence

Projet pédagogique - INP Bordeaux

---

**Bon courage pour votre projet ! 🚀**
