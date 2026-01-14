# Guide de démarrage rapide - Projet MNIST

## 🚀 Démarrage Rapide (5 minutes)

### 1. Lancer l'environnement Docker

```bash
cd docker
docker-compose up -d --build
```

Sur Windows avec PowerShell, remplacez `./student.sh` par :
```powershell
docker exec -it student_gpu_projet_mnist /bin/bash
```

### 2. Premiers tests dans le conteneur

```bash
# Vérifier l'installation
python3 -c "import torch; print(torch.__version__)"

# Explorer MNIST
cd /workspace/training
python3 explore_mnist.py
```

### 3. Entraîner rapidement un modèle

```bash
# MLP (5-10 minutes)
python3 train_mlp.py

# CNN (10-15 minutes)
python3 train_cnn.py
```

### 4. Compiler et tester l'inférence C

```bash
# Sortir du conteneur
exit

# Compiler le code C
cd inference_c
make

# Tester (après avoir exporté les poids)
cd ../training
python3 export_weights.py

cd ../inference_c
./bin/mnist_inference ../models/mlp_model_weights.txt
```

## 📋 Checklist des tâches

### Séance 1
- [ ] Se connecter à la Raspberry Pi
- [ ] Tester la caméra (`rpicam-hello`)
- [ ] Lancer Docker et explorer MNIST
- [ ] Créer 20 images de chaque chiffre (0-9) avec Paint
- [ ] Prétraiter les images personnalisées

### Séance 2
- [ ] Entraîner le MLP sans augmentation
- [ ] Entraîner le MLP avec augmentation
- [ ] Entraîner le CNN sans augmentation
- [ ] Entraîner le CNN avec augmentation
- [ ] Comparer les performances
- [ ] Générer les graphiques et matrices de confusion

### Séance 3
- [ ] Exporter les poids des modèles
- [ ] Implémenter le forward pass en C
- [ ] Compiler le code C
- [ ] Valider les prédictions C vs Python
- [ ] Mesurer les temps d'inférence

### Séance 4
- [ ] Intégrer la caméra Raspberry Pi
- [ ] Développer l'application temps réel
- [ ] Tester avec des chiffres manuscrits
- [ ] Optimiser les performances
- [ ] Préparer la démonstration

## 🎯 Commandes Essentielles

### Docker
```bash
# Construire et lancer
docker-compose up -d --build

# Accéder au conteneur (Linux/Mac)
./student.sh

# Accéder au conteneur (Windows PowerShell)
docker exec -it student_gpu_projet_mnist /bin/bash

# Arrêter
docker-compose down

# Copier des fichiers
docker cp fichier.py student_gpu_projet_mnist:/workspace/
docker cp student_gpu_projet_mnist:/workspace/models ./
```

### Raspberry Pi
```bash
# Connexion SSH
ssh votre_login@<IP_RASPBERRY>

# Transfert de fichiers vers la Pi
scp -r inference_c/ votre_login@<IP>:~/projet/

# Transfert depuis la Pi
scp votre_login@<IP>:~/projet/results.txt ./

# Tester la caméra
rpicam-hello --list-cameras
rpicam-still -o test.jpg
rpicam-vid -t 10000 -o test.h264
```

### Compilation C
```bash
# Compilation standard
make

# Nettoyage
make clean

# Recompilation complète
make rebuild

# Test automatique
make test

# Benchmark de performance
make benchmark

# Afficher les options
make help
```

### Python
```bash
# Exploration
python3 explore_mnist.py

# Entraînement
python3 train_mlp.py
python3 train_cnn.py

# Comparaison
python3 compare_models.py

# Export des poids
python3 export_weights.py

# Test sur données personnalisées
python3 test_custom_data.py

# Prétraitement
cd ../utils
python3 preprocess_images.py
```

## 📊 Structure des Fichiers Générés

Après l'entraînement, vous devriez avoir :

```
models/
├── mlp_model.pth              # Modèle MLP sans augmentation
├── mlp_model_aug.pth          # Modèle MLP avec augmentation
├── cnn_model.pth              # Modèle CNN sans augmentation
├── cnn_model_aug.pth          # Modèle CNN avec augmentation
├── mlp_model_weights.txt      # Poids MLP au format texte
├── mlp_model_metadata.json    # Métadonnées du MLP
├── cnn_model_weights.txt      # Poids CNN au format texte
└── cnn_model_metadata.json    # Métadonnées du CNN

docs/
├── mnist_samples.png          # Échantillons MNIST
├── mnist_distribution.png     # Distribution des classes
├── mlp_training_history.png   # Courbes d'apprentissage MLP
├── cnn_training_history.png   # Courbes d'apprentissage CNN
├── mlp_confusion_matrix.png   # Matrice de confusion MLP
├── cnn_confusion_matrix.png   # Matrice de confusion CNN
└── mlp_vs_cnn_comparison.png  # Comparaison graphique
```

## 🐛 Problèmes Courants

### Docker ne démarre pas
```bash
# Vérifier que Docker est en cours d'exécution
docker ps

# Relancer Docker Desktop (Windows/Mac)

# Nettoyer et reconstruire
docker-compose down
docker system prune -a
docker-compose up -d --build
```

### Erreur "Permission denied" sur student.sh
```bash
chmod +x student.sh
./student.sh
```

### Le modèle ne se charge pas en C
```bash
# Vérifier que les poids sont exportés
ls -lh ../models/*_weights.txt

# Réexporter si nécessaire
cd training
python3 export_weights.py
```

### Erreur de compilation C
```bash
# Installer les dépendances manquantes
sudo apt-get update
sudo apt-get install build-essential

# Vérifier gcc
gcc --version

# Nettoyer et recompiler
make clean
make
```

### OpenCV non trouvé
```bash
# Sur Raspberry Pi
sudo apt-get install libopencv-dev

# Vérifier l'installation
pkg-config --modversion opencv4
```

## 💡 Astuces

1. **Sauvegardez régulièrement** : Les modèles entraînés sont sauvegardés automatiquement, mais copiez-les hors du conteneur Docker par sécurité.

2. **Utilisez le GPU** si disponible : Modifiez le `docker-compose.yml` pour activer le support GPU NVIDIA.

3. **Testez d'abord sur PC** : Compilez et testez le code C sur votre machine avant de le transférer sur la Raspberry Pi.

4. **Commencez simple** : Implémentez d'abord le MLP en C (plus simple), puis passez au CNN.

5. **Documentez au fur et à mesure** : Prenez des notes pendant le développement pour faciliter la rédaction du rapport.

## 📞 Support

En cas de problème :
1. Consultez la documentation dans `README.md`
2. Vérifiez les logs : `docker logs student_gpu_projet_mnist`
3. Contactez l'enseignant : frederic.chatrie@bordeaux-inp.fr

Bon travail ! 🎓
