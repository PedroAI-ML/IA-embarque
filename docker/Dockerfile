# Dockerfile pour environnement PyTorch/TensorFlow
# Base image avec Python 3.10
FROM python:3.10-slim

# Installation des dépendances système
RUN apt-get update && apt-get install -y \
    build-essential \
    cmake \
    git \
    wget \
    libopencv-dev \
    && rm -rf /var/lib/apt/lists/*

# Définir le répertoire de travail
WORKDIR /workspace

# Mise à jour de pip
RUN pip install --upgrade pip setuptools wheel

# Installation des bibliothèques Python par groupes
# Groupe 1: Core scientific packages
RUN pip install --no-cache-dir \
    numpy \
    scipy \
    matplotlib \
    pillow

# Groupe 2: PyTorch CPU (RTX 5060 requiert PyTorch 2.6+ non encore stable)
# Mode CPU suffisant pour MNIST (~2-5 min/epoch)
RUN pip install --no-cache-dir \
    torch torchvision torchaudio

# Groupe 3: Machine Learning packages
RUN pip install --no-cache-dir \
    scikit-learn \
    pandas \
    seaborn

# Groupe 4: Computer Vision
RUN pip install --no-cache-dir \
    opencv-python-headless

# Groupe 5: Jupyter (optionnel, commenter si non nécessaire)
RUN pip install --no-cache-dir \
    jupyter \
    notebook

# Créer les répertoires nécessaires
RUN mkdir -p /workspace/training /workspace/models /workspace/data

# Exposer le port pour Jupyter (optionnel)
EXPOSE 8888

# Commande par défaut
CMD ["/bin/bash"]

