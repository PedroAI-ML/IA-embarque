"""
Script pour tester les modèles entraînés sur la base de données personnalisée
"""

import torch
import torchvision.transforms as transforms
import numpy as np
import os
from PIL import Image
import matplotlib.pyplot as plt
from train_mlp import MLP
from train_cnn import CNN

def load_custom_dataset(data_dir):
    """Charge les images de la base de données personnalisée"""
    images = []
    labels = []
    
    for digit in range(10):
        digit_dir = os.path.join(data_dir, str(digit))
        if not os.path.exists(digit_dir):
            continue
        
        for filename in os.listdir(digit_dir):
            if filename.endswith(('.txt', '.npy', '.png', '.jpg', '.bmp')):
                file_path = os.path.join(digit_dir, filename)
                
                try:
                    if filename.endswith('.txt'):
                        img = np.loadtxt(file_path).reshape(28, 28)
                    elif filename.endswith('.npy'):
                        img = np.load(file_path)
                    else:
                        img = Image.open(file_path).convert('L')
                        img = np.array(img.resize((28, 28))) / 255.0
                    
                    images.append(img)
                    labels.append(digit)
                except Exception as e:
                    print(f"Erreur lors du chargement de {file_path}: {e}")
    
    return np.array(images), np.array(labels)

def test_model_on_custom_data(model_path, model_type='mlp', data_dir='../data/custom_digits/processed'):
    """Teste un modèle sur la base de données personnalisée"""
    
    # Charger le modèle
    checkpoint = torch.load(model_path, map_location='cpu')
    
    if model_type == 'mlp':
        model = MLP(input_size=784, hidden_sizes=[256, 128], num_classes=10)
    else:
        model = CNN(num_classes=10)
    
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    # Charger les données personnalisées
    print(f"Chargement des données depuis {data_dir}...")
    images, labels = load_custom_dataset(data_dir)
    
    if len(images) == 0:
        print("Aucune image trouvée!")
        return
    
    print(f"Nombre d'images: {len(images)}")
    
    # Préparer les données
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])
    
    # Prédictions
    correct = 0
    predictions = []
    
    with torch.no_grad():
        for img, label in zip(images, labels):
            # Convertir en tensor
            img_tensor = torch.FloatTensor(img).unsqueeze(0).unsqueeze(0)
            
            # Normaliser
            img_tensor = (img_tensor - 0.1307) / 0.3081
            
            # Prédire
            output = model(img_tensor)
            pred = output.argmax(dim=1).item()
            
            predictions.append(pred)
            if pred == label:
                correct += 1
    
    # Résultats
    accuracy = 100 * correct / len(images)
    
    print(f"\n{'='*60}")
    print(f"RÉSULTATS SUR LA BASE DE DONNÉES PERSONNALISÉE")
    print(f"{'='*60}")
    print(f"Modèle: {model_type.upper()}")
    print(f"Précision: {accuracy:.2f}% ({correct}/{len(images)})")
    print(f"{'='*60}\n")
    
    # Afficher quelques prédictions
    n_samples = min(10, len(images))
    fig, axes = plt.subplots(2, 5, figsize=(12, 6))
    axes = axes.ravel()
    
    for i in range(n_samples):
        axes[i].imshow(images[i], cmap='gray')
        color = 'green' if predictions[i] == labels[i] else 'red'
        axes[i].set_title(f'Vrai: {labels[i]}, Prédit: {predictions[i]}', color=color)
        axes[i].axis('off')
    
    plt.tight_layout()
    plt.savefig(f'../docs/{model_type}_custom_predictions.png', dpi=150)
    print(f"Prédictions sauvegardées dans docs/{model_type}_custom_predictions.png")
    plt.show()
    
    return accuracy

def main():
    """Teste tous les modèles sur les données personnalisées"""
    
    models = [
        ('../models/mlp_model.pth', 'mlp'),
        ('../models/mlp_model_aug.pth', 'mlp'),
        ('../models/cnn_model.pth', 'cnn'),
        ('../models/cnn_model_aug.pth', 'cnn')
    ]
    
    results = {}
    
    for model_path, model_type in models:
        if os.path.exists(model_path):
            print(f"\n{'='*60}")
            print(f"Test de {os.path.basename(model_path)}")
            print(f"{'='*60}")
            
            acc = test_model_on_custom_data(model_path, model_type)
            results[os.path.basename(model_path)] = acc
        else:
            print(f"\nModèle non trouvé: {model_path}")
    
    # Résumé
    if results:
        print(f"\n{'='*60}")
        print("RÉSUMÉ DES RÉSULTATS")
        print(f"{'='*60}")
        for model_name, acc in results.items():
            print(f"{model_name:<30}: {acc:>6.2f}%")
        print(f"{'='*60}")

if __name__ == "__main__":
    main()
