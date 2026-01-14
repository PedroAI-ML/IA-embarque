"""
Script d'exploration du dataset MNIST
Séance 1 - Analyse et visualisation des données
"""

import torch
import torchvision
import torchvision.transforms as transforms
import matplotlib.pyplot as plt
import numpy as np
import os
from collections import Counter

def load_mnist():
    """Charge le dataset MNIST"""
    transform = transforms.Compose([
        transforms.ToTensor(),
    ])
    
    train_dataset = torchvision.datasets.MNIST(
        root='../data', 
        train=True, 
        download=True, 
        transform=transform
    )
    
    test_dataset = torchvision.datasets.MNIST(
        root='../data', 
        train=False, 
        download=True, 
        transform=transform
    )
    
    return train_dataset, test_dataset

def visualize_samples(dataset, n_samples=10):
    """Affiche quelques échantillons du dataset"""
    # Créer le répertoire docs s'il n'existe pas
    os.makedirs('../docs', exist_ok=True)
    
    fig, axes = plt.subplots(2, 5, figsize=(12, 6))
    axes = axes.ravel()
    
    for i in range(n_samples):
        image, label = dataset[i]
        axes[i].imshow(image.squeeze(), cmap='gray')
        axes[i].set_title(f'Label: {label}')
        axes[i].axis('off')
    
    plt.tight_layout()
    plt.savefig('../docs/mnist_samples.png', dpi=150)
    print("Échantillons sauvegardés dans docs/mnist_samples.png")
    plt.show()

def analyze_distribution(dataset):
    """Analyse la distribution des classes"""
    # Créer le répertoire docs s'il n'existe pas
    os.makedirs('../docs', exist_ok=True)
    
    labels = [label for _, label in dataset]
    label_counts = Counter(labels)
    
    print("\n=== Distribution des classes ===")
    for digit in sorted(label_counts.keys()):
        print(f"Chiffre {digit}: {label_counts[digit]} images")
    
    # Visualisation
    plt.figure(figsize=(10, 6))
    plt.bar(label_counts.keys(), label_counts.values())
    plt.xlabel('Chiffre')
    plt.ylabel('Nombre d\'images')
    plt.title('Distribution des classes dans MNIST')
    plt.xticks(range(10))
    plt.grid(True, alpha=0.3)
    plt.savefig('../docs/mnist_distribution.png', dpi=150)
    print("Distribution sauvegardée dans docs/mnist_distribution.png")
    plt.show()

def compute_statistics(dataset):
    """Calcule les statistiques sur les pixels"""
    # Créer le répertoire docs s'il n'existe pas
    os.makedirs('../docs', exist_ok=True)
    
    print("\n=== Statistiques sur les pixels ===")
    
    # Charger toutes les images
    all_images = []
    for i in range(min(1000, len(dataset))):  # Échantillon de 1000 images
        image, _ = dataset[i]
        all_images.append(image.numpy())
    
    all_images = np.array(all_images)
    
    mean = np.mean(all_images)
    std = np.std(all_images)
    min_val = np.min(all_images)
    max_val = np.max(all_images)
    
    print(f"Moyenne des pixels: {mean:.4f}")
    print(f"Écart-type: {std:.4f}")
    print(f"Valeur minimale: {min_val:.4f}")
    print(f"Valeur maximale: {max_val:.4f}")
    print(f"Forme des images: {all_images[0].shape}")
    
    # Histogramme des valeurs de pixels
    plt.figure(figsize=(10, 6))
    plt.hist(all_images.flatten(), bins=50, edgecolor='black')
    plt.xlabel('Valeur du pixel (normalisée 0-1)')
    plt.ylabel('Fréquence')
    plt.title('Distribution des valeurs de pixels')
    plt.grid(True, alpha=0.3)
    plt.savefig('../docs/pixel_distribution.png', dpi=150)
    print("Histogramme sauvegardé dans docs/pixel_distribution.png")
    plt.show()

def visualize_digit_variations(dataset, digit=3, n_samples=10):
    """Affiche différentes variations d'un même chiffre"""
    # Créer le répertoire docs s'il n'existe pas
    os.makedirs('../docs', exist_ok=True)
    
    # Trouver toutes les images du chiffre spécifié
    digit_indices = [i for i in range(len(dataset)) if dataset[i][1] == digit]
    
    fig, axes = plt.subplots(2, 5, figsize=(12, 6))
    axes = axes.ravel()
    
    for i in range(n_samples):
        idx = digit_indices[i]
        image, label = dataset[idx]
        axes[i].imshow(image.squeeze(), cmap='gray')
        axes[i].set_title(f'Exemple {i+1}')
        axes[i].axis('off')
    
    plt.suptitle(f'Variations du chiffre {digit}')
    plt.tight_layout()
    plt.savefig(f'../docs/digit_{digit}_variations.png', dpi=150)
    print(f"Variations sauvegardées dans docs/digit_{digit}_variations.png")
    plt.show()

def main():
    """Fonction principale d'exploration"""
    print("=" * 60)
    print("EXPLORATION DU DATASET MNIST")
    print("=" * 60)
    
    # Charger les données
    print("\nChargement du dataset MNIST...")
    train_dataset, test_dataset = load_mnist()
    
    print(f"\nNombre d'images d'entraînement: {len(train_dataset)}")
    print(f"Nombre d'images de test: {len(test_dataset)}")
    
    # Visualiser des échantillons
    print("\nGénération des visualisations...")
    visualize_samples(train_dataset)
    
    # Analyser la distribution
    analyze_distribution(train_dataset)
    
    # Calculer les statistiques
    compute_statistics(train_dataset)
    
    # Visualiser les variations d'un chiffre
    visualize_digit_variations(train_dataset, digit=3)
    
    print("\n" + "=" * 60)
    print("Exploration terminée avec succès!")
    print("=" * 60)

if __name__ == "__main__":
    main()
