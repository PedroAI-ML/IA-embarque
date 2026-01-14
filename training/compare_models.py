"""
Comparaison des performances MLP vs CNN
Séance 2 - Analyse comparative des deux architectures
"""

import json
import matplotlib.pyplot as plt
import numpy as np
import torch
import os

def load_model_info(model_path):
    """Charge les informations d'un modèle sauvegardé"""
    if os.path.exists(model_path):
        checkpoint = torch.load(model_path, map_location='cpu')
        return checkpoint
    return None

def load_history(history_path):
    """Charge l'historique d'entraînement"""
    if os.path.exists(history_path):
        with open(history_path, 'r') as f:
            return json.load(f)
    return None

def compare_models():
    """Compare les performances MLP vs CNN"""
    
    print("=" * 70)
    print("COMPARAISON MLP vs CNN")
    print("=" * 70)
    
    # Charger les informations des modèles
    mlp_info = load_model_info('../models/mlp_model.pth')
    cnn_info = load_model_info('../models/cnn_model.pth')
    
    mlp_info_aug = load_model_info('../models/mlp_model_aug.pth')
    cnn_info_aug = load_model_info('../models/cnn_model_aug.pth')
    
    mlp_history = load_history('../models/mlp_history.json')
    cnn_history = load_history('../models/cnn_history.json')
    
    mlp_history_aug = load_history('../models/mlp_history_aug.json')
    cnn_history_aug = load_history('../models/cnn_history_aug.json')
    
    # Tableau comparatif
    print("\n### SANS AUGMENTATION DE DONNÉES ###\n")
    print(f"{'Métrique':<30} {'MLP':<20} {'CNN':<20}")
    print("-" * 70)
    
    if mlp_info and cnn_info:
        print(f"{'Précision test (%)':<30} {mlp_info['test_accuracy']:<20.2f} {cnn_info['test_accuracy']:<20.2f}")
        print(f"{'Nombre de paramètres':<30} {mlp_info['num_parameters']:<20,} {cnn_info['num_parameters']:<20,}")
        print(f"{'Temps entraînement (s)':<30} {mlp_info['training_time']:<20.2f} {cnn_info['training_time']:<20.2f}")
        
        # Taille mémoire (estimation)
        mlp_size = mlp_info['num_parameters'] * 4 / (1024 * 1024)  # MB (float32)
        cnn_size = cnn_info['num_parameters'] * 4 / (1024 * 1024)
        print(f"{'Taille mémoire (MB)':<30} {mlp_size:<20.2f} {cnn_size:<20.2f}")
    
    print("\n### AVEC AUGMENTATION DE DONNÉES ###\n")
    print(f"{'Métrique':<30} {'MLP':<20} {'CNN':<20}")
    print("-" * 70)
    
    if mlp_info_aug and cnn_info_aug:
        print(f"{'Précision test (%)':<30} {mlp_info_aug['test_accuracy']:<20.2f} {cnn_info_aug['test_accuracy']:<20.2f}")
        print(f"{'Nombre de paramètres':<30} {mlp_info_aug['num_parameters']:<20,} {cnn_info_aug['num_parameters']:<20,}")
        print(f"{'Temps entraînement (s)':<30} {mlp_info_aug['training_time']:<20.2f} {cnn_info_aug['training_time']:<20.2f}")
    
    # Graphique comparatif des accuracies
    if mlp_history and cnn_history:
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        
        # Sans augmentation - Loss
        axes[0, 0].plot(mlp_history['train_loss'], label='MLP Train', linewidth=2)
        axes[0, 0].plot(mlp_history['test_loss'], label='MLP Test', linewidth=2, linestyle='--')
        axes[0, 0].plot(cnn_history['train_loss'], label='CNN Train', linewidth=2)
        axes[0, 0].plot(cnn_history['test_loss'], label='CNN Test', linewidth=2, linestyle='--')
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('Loss')
        axes[0, 0].set_title('Comparaison Loss (Sans augmentation)')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        
        # Sans augmentation - Accuracy
        axes[0, 1].plot(mlp_history['train_acc'], label='MLP Train', linewidth=2)
        axes[0, 1].plot(mlp_history['test_acc'], label='MLP Test', linewidth=2, linestyle='--')
        axes[0, 1].plot(cnn_history['train_acc'], label='CNN Train', linewidth=2)
        axes[0, 1].plot(cnn_history['test_acc'], label='CNN Test', linewidth=2, linestyle='--')
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].set_ylabel('Accuracy (%)')
        axes[0, 1].set_title('Comparaison Accuracy (Sans augmentation)')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)
        
        # Avec augmentation - Loss
        if mlp_history_aug and cnn_history_aug:
            axes[1, 0].plot(mlp_history_aug['train_loss'], label='MLP Train', linewidth=2)
            axes[1, 0].plot(mlp_history_aug['test_loss'], label='MLP Test', linewidth=2, linestyle='--')
            axes[1, 0].plot(cnn_history_aug['train_loss'], label='CNN Train', linewidth=2)
            axes[1, 0].plot(cnn_history_aug['test_loss'], label='CNN Test', linewidth=2, linestyle='--')
            axes[1, 0].set_xlabel('Epoch')
            axes[1, 0].set_ylabel('Loss')
            axes[1, 0].set_title('Comparaison Loss (Avec augmentation)')
            axes[1, 0].legend()
            axes[1, 0].grid(True, alpha=0.3)
            
            # Avec augmentation - Accuracy
            axes[1, 1].plot(mlp_history_aug['train_acc'], label='MLP Train', linewidth=2)
            axes[1, 1].plot(mlp_history_aug['test_acc'], label='MLP Test', linewidth=2, linestyle='--')
            axes[1, 1].plot(cnn_history_aug['train_acc'], label='CNN Train', linewidth=2)
            axes[1, 1].plot(cnn_history_aug['test_acc'], label='CNN Test', linewidth=2, linestyle='--')
            axes[1, 1].set_xlabel('Epoch')
            axes[1, 1].set_ylabel('Accuracy (%)')
            axes[1, 1].set_title('Comparaison Accuracy (Avec augmentation)')
            axes[1, 1].legend()
            axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('../docs/mlp_vs_cnn_comparison.png', dpi=150)
        print("\nGraphique de comparaison sauvegardé: docs/mlp_vs_cnn_comparison.png")
        plt.show()
    
    # Graphique comparatif des métriques
    if mlp_info and cnn_info:
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        
        models = ['MLP\n(sans aug)', 'CNN\n(sans aug)', 'MLP\n(avec aug)', 'CNN\n(avec aug)']
        accuracies = [
            mlp_info['test_accuracy'],
            cnn_info['test_accuracy'],
            mlp_info_aug['test_accuracy'] if mlp_info_aug else 0,
            cnn_info_aug['test_accuracy'] if cnn_info_aug else 0
        ]
        params = [
            mlp_info['num_parameters'] / 1000,
            cnn_info['num_parameters'] / 1000,
            mlp_info_aug['num_parameters'] / 1000 if mlp_info_aug else 0,
            cnn_info_aug['num_parameters'] / 1000 if cnn_info_aug else 0
        ]
        times = [
            mlp_info['training_time'],
            cnn_info['training_time'],
            mlp_info_aug['training_time'] if mlp_info_aug else 0,
            cnn_info_aug['training_time'] if cnn_info_aug else 0
        ]
        
        # Accuracy
        colors = ['#3498db', '#e74c3c', '#3498db', '#e74c3c']
        axes[0].bar(models, accuracies, color=colors, alpha=0.7)
        axes[0].set_ylabel('Accuracy (%)')
        axes[0].set_title('Précision des modèles')
        axes[0].set_ylim([90, 100])
        axes[0].grid(True, alpha=0.3, axis='y')
        
        # Nombre de paramètres
        axes[1].bar(models, params, color=colors, alpha=0.7)
        axes[1].set_ylabel('Nombre de paramètres (x1000)')
        axes[1].set_title('Complexité des modèles')
        axes[1].grid(True, alpha=0.3, axis='y')
        
        # Temps d'entraînement
        axes[2].bar(models, times, color=colors, alpha=0.7)
        axes[2].set_ylabel('Temps (secondes)')
        axes[2].set_title('Temps d\'entraînement')
        axes[2].grid(True, alpha=0.3, axis='y')
        
        plt.tight_layout()
        plt.savefig('../docs/models_metrics_comparison.png', dpi=150)
        print("Graphique des métriques sauvegardé: docs/models_metrics_comparison.png")
        plt.show()
    
    # Analyse et recommandations
    print("\n### ANALYSE ET RECOMMANDATIONS ###\n")
    
    if mlp_info and cnn_info:
        if cnn_info['test_accuracy'] > mlp_info['test_accuracy']:
            diff = cnn_info['test_accuracy'] - mlp_info['test_accuracy']
            print(f"✓ Le CNN surpasse le MLP de {diff:.2f}% en précision")
        
        if cnn_info['num_parameters'] > mlp_info['num_parameters']:
            ratio = cnn_info['num_parameters'] / mlp_info['num_parameters']
            print(f"✗ Le CNN a {ratio:.1f}x plus de paramètres que le MLP")
        
        if cnn_info['training_time'] > mlp_info['training_time']:
            ratio = cnn_info['training_time'] / mlp_info['training_time']
            print(f"✗ Le CNN prend {ratio:.1f}x plus de temps à entraîner")
        
        print("\nRecommandations:")
        print("- Pour la précision maximale: utiliser le CNN")
        print("- Pour le déploiement embarqué: le MLP est plus léger et rapide")
        print("- L'augmentation de données améliore la robustesse des deux modèles")
    
    print("\n" + "=" * 70)

if __name__ == "__main__":
    compare_models()
