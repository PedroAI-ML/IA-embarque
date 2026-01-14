"""
Entraînement d'un MLP (Multi-Layer Perceptron) sur MNIST
Séance 2 - Architecture simple avec couches entièrement connectées
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import torchvision
import torchvision.transforms as transforms
import matplotlib.pyplot as plt
import numpy as np
import time
import json
from sklearn.metrics import confusion_matrix, classification_report
import seaborn as sns

class MLP(nn.Module):
    """Architecture MLP pour la classification MNIST"""
    def __init__(self, input_size=784, hidden_sizes=[256, 128], num_classes=10):
        super(MLP, self).__init__()
        
        layers = []
        prev_size = input_size
        
        # Couches cachées
        for hidden_size in hidden_sizes:
            layers.append(nn.Linear(prev_size, hidden_size))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(0.2))
            prev_size = hidden_size
        
        # Couche de sortie
        layers.append(nn.Linear(prev_size, num_classes))
        
        self.network = nn.Sequential(*layers)
        
    def forward(self, x):
        # Aplatir l'image 28x28 en vecteur 784
        x = x.view(x.size(0), -1)
        return self.network(x)

def load_data(batch_size=128, augmentation=False):
    """Charge le dataset MNIST avec ou sans augmentation"""
    
    if augmentation:
        train_transform = transforms.Compose([
            transforms.RandomRotation(10),
            transforms.RandomAffine(0, translate=(0.1, 0.1)),
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,))
        ])
    else:
        train_transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,))
        ])
    
    test_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])
    
    train_dataset = torchvision.datasets.MNIST(
        root='../data', 
        train=True, 
        download=True, 
        transform=train_transform
    )
    
    test_dataset = torchvision.datasets.MNIST(
        root='../data', 
        train=False, 
        download=True, 
        transform=test_transform
    )
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    
    return train_loader, test_loader

def train_epoch(model, train_loader, criterion, optimizer, device):
    """Entraîne le modèle pendant une époque"""
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    
    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)
        
        # Forward pass
        outputs = model(images)
        loss = criterion(outputs, labels)
        
        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        # Statistiques
        running_loss += loss.item()
        _, predicted = torch.max(outputs.data, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()
    
    epoch_loss = running_loss / len(train_loader)
    epoch_acc = 100 * correct / total
    
    return epoch_loss, epoch_acc

def evaluate(model, test_loader, criterion, device):
    """Évalue le modèle sur l'ensemble de test"""
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    all_predictions = []
    all_labels = []
    
    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            
            outputs = model(images)
            loss = criterion(outputs, labels)
            
            running_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            
            all_predictions.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    
    test_loss = running_loss / len(test_loader)
    test_acc = 100 * correct / total
    
    return test_loss, test_acc, all_predictions, all_labels

def plot_training_history(history, augmentation=False):
    """Affiche les courbes d'apprentissage"""
    suffix = "_aug" if augmentation else ""
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    # Loss
    ax1.plot(history['train_loss'], label='Train Loss')
    ax1.plot(history['test_loss'], label='Test Loss')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.set_title('Loss pendant l\'entraînement')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Accuracy
    ax2.plot(history['train_acc'], label='Train Accuracy')
    ax2.plot(history['test_acc'], label='Test Accuracy')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Accuracy (%)')
    ax2.set_title('Accuracy pendant l\'entraînement')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f'../docs/mlp_training_history{suffix}.png', dpi=150)
    print(f"Courbes d'apprentissage sauvegardées dans docs/mlp_training_history{suffix}.png")
    plt.show()

def plot_confusion_matrix(y_true, y_pred, augmentation=False):
    """Affiche la matrice de confusion"""
    suffix = "_aug" if augmentation else ""
    
    cm = confusion_matrix(y_true, y_pred)
    
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=range(10), yticklabels=range(10))
    plt.xlabel('Prédiction')
    plt.ylabel('Vraie valeur')
    plt.title('Matrice de confusion - MLP')
    plt.tight_layout()
    plt.savefig(f'../docs/mlp_confusion_matrix{suffix}.png', dpi=150)
    print(f"Matrice de confusion sauvegardée dans docs/mlp_confusion_matrix{suffix}.png")
    plt.show()

def count_parameters(model):
    """Compte le nombre de paramètres du modèle"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def train_mlp(epochs=20, batch_size=128, learning_rate=0.001, augmentation=False):
    """Fonction principale d'entraînement"""
    
    suffix = "_aug" if augmentation else ""
    aug_text = "avec augmentation" if augmentation else "sans augmentation"
    
    print("=" * 60)
    print(f"ENTRAÎNEMENT DU MLP {aug_text.upper()}")
    print("=" * 60)
    
    # Device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\nDevice utilisé: {device}")
    
    # Charger les données
    print(f"\nChargement des données {aug_text}...")
    train_loader, test_loader = load_data(batch_size, augmentation)
    
    # Créer le modèle
    model = MLP(input_size=784, hidden_sizes=[256, 128], num_classes=10)
    model = model.to(device)
    
    print(f"\nNombre de paramètres: {count_parameters(model):,}")
    print(f"\nArchitecture du modèle:")
    print(model)
    
    # Loss et optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    
    # Entraînement
    history = {
        'train_loss': [],
        'train_acc': [],
        'test_loss': [],
        'test_acc': []
    }
    
    start_time = time.time()
    
    print(f"\nDébut de l'entraînement ({epochs} époques)...")
    for epoch in range(epochs):
        # Entraîner
        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, device)
        
        # Évaluer
        test_loss, test_acc, _, _ = evaluate(model, test_loader, criterion, device)
        
        # Enregistrer l'historique
        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['test_loss'].append(test_loss)
        history['test_acc'].append(test_acc)
        
        print(f"Epoch [{epoch+1}/{epochs}] - "
              f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}% - "
              f"Test Loss: {test_loss:.4f}, Test Acc: {test_acc:.2f}%")
    
    training_time = time.time() - start_time
    print(f"\nTemps d'entraînement total: {training_time:.2f}s")
    
    # Évaluation finale
    print("\nÉvaluation finale...")
    test_loss, test_acc, predictions, labels = evaluate(model, test_loader, criterion, device)
    
    print(f"\nPrécision finale sur le test: {test_acc:.2f}%")
    
    # Rapport de classification
    print("\nRapport de classification:")
    print(classification_report(labels, predictions, target_names=[str(i) for i in range(10)]))
    
    # Sauvegarder le modèle
    model_path = f'../models/mlp_model{suffix}.pth'
    torch.save({
        'model_state_dict': model.state_dict(),
        'architecture': {
            'input_size': 784,
            'hidden_sizes': [256, 128],
            'num_classes': 10
        },
        'test_accuracy': test_acc,
        'num_parameters': count_parameters(model),
        'training_time': training_time,
        'augmentation': augmentation
    }, model_path)
    print(f"\nModèle sauvegardé: {model_path}")
    
    # Sauvegarder l'historique
    history_path = f'../models/mlp_history{suffix}.json'
    with open(history_path, 'w') as f:
        json.dump(history, f, indent=2)
    print(f"Historique sauvegardé: {history_path}")
    
    # Visualisations
    print("\nGénération des visualisations...")
    plot_training_history(history, augmentation)
    plot_confusion_matrix(labels, predictions, augmentation)
    
    print("\n" + "=" * 60)
    print("Entraînement terminé avec succès!")
    print("=" * 60)
    
    return model, history, test_acc

if __name__ == "__main__":
    # Entraîner sans augmentation
    print("\n### ENTRAÎNEMENT SANS AUGMENTATION ###\n")
    model1, history1, acc1 = train_mlp(epochs=20, augmentation=False)
    
    # Entraîner avec augmentation
    print("\n\n### ENTRAÎNEMENT AVEC AUGMENTATION ###\n")
    model2, history2, acc2 = train_mlp(epochs=20, augmentation=True)
    
    # Comparaison
    print("\n" + "=" * 60)
    print("COMPARAISON DES RÉSULTATS")
    print("=" * 60)
    print(f"Précision sans augmentation: {acc1:.2f}%")
    print(f"Précision avec augmentation: {acc2:.2f}%")
    print(f"Amélioration: {acc2 - acc1:.2f}%")
