"""
Entraînement d'un CNN (Convolutional Neural Network) sur MNIST
Séance 2 - Architecture avec couches convolutives et pooling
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

class CNN(nn.Module):
    """Architecture CNN pour la classification MNIST"""
    def __init__(self, num_classes=10):
        super(CNN, self).__init__()
        
        # Bloc convolutif 1
        self.conv1 = nn.Conv2d(in_channels=1, out_channels=32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.relu1 = nn.ReLU()
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)  # 28x28 -> 14x14
        
        # Bloc convolutif 2
        self.conv2 = nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        self.relu2 = nn.ReLU()
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)  # 14x14 -> 7x7
        
        # Bloc convolutif 3 (optionnel)
        self.conv3 = nn.Conv2d(in_channels=64, out_channels=128, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(128)
        self.relu3 = nn.ReLU()
        
        # Couches fully connected
        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear(128 * 7 * 7, 256)
        self.relu4 = nn.ReLU()
        self.dropout = nn.Dropout(0.5)
        self.fc2 = nn.Linear(256, num_classes)
        
    def forward(self, x):
        # Bloc 1
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu1(x)
        x = self.pool1(x)
        
        # Bloc 2
        x = self.conv2(x)
        x = self.bn2(x)
        x = self.relu2(x)
        x = self.pool2(x)
        
        # Bloc 3
        x = self.conv3(x)
        x = self.bn3(x)
        x = self.relu3(x)
        
        # Fully connected
        x = self.flatten(x)
        x = self.fc1(x)
        x = self.relu4(x)
        x = self.dropout(x)
        x = self.fc2(x)
        
        return x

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
    plt.savefig(f'../docs/cnn_training_history{suffix}.png', dpi=150)
    print(f"Courbes d'apprentissage sauvegardées dans docs/cnn_training_history{suffix}.png")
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
    plt.title('Matrice de confusion - CNN')
    plt.tight_layout()
    plt.savefig(f'../docs/cnn_confusion_matrix{suffix}.png', dpi=150)
    print(f"Matrice de confusion sauvegardée dans docs/cnn_confusion_matrix{suffix}.png")
    plt.show()

def visualize_feature_maps(model, test_loader, device):
    """Visualise les feature maps des couches convolutives"""
    model.eval()
    
    # Obtenir une image de test
    images, labels = next(iter(test_loader))
    image = images[0:1].to(device)
    
    # Forward pass avec hooks pour capturer les activations
    activations = {}
    
    def get_activation(name):
        def hook(model, input, output):
            activations[name] = output.detach()
        return hook
    
    model.conv1.register_forward_hook(get_activation('conv1'))
    model.conv2.register_forward_hook(get_activation('conv2'))
    model.conv3.register_forward_hook(get_activation('conv3'))
    
    with torch.no_grad():
        _ = model(image)
    
    # Visualiser les feature maps de la première couche
    conv1_maps = activations['conv1'].squeeze()
    
    fig, axes = plt.subplots(4, 8, figsize=(16, 8))
    axes = axes.ravel()
    
    for i in range(min(32, len(axes))):
        axes[i].imshow(conv1_maps[i].cpu(), cmap='viridis')
        axes[i].axis('off')
        axes[i].set_title(f'Map {i+1}', fontsize=8)
    
    plt.suptitle('Feature Maps - Première couche convolutive')
    plt.tight_layout()
    plt.savefig('../docs/cnn_feature_maps.png', dpi=150)
    print("Feature maps sauvegardées dans docs/cnn_feature_maps.png")
    plt.show()

def count_parameters(model):
    """Compte le nombre de paramètres du modèle"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def train_cnn(epochs=15, batch_size=128, learning_rate=0.001, augmentation=False):
    """Fonction principale d'entraînement"""
    
    suffix = "_aug" if augmentation else ""
    aug_text = "avec augmentation" if augmentation else "sans augmentation"
    
    print("=" * 60)
    print(f"ENTRAÎNEMENT DU CNN {aug_text.upper()}")
    print("=" * 60)
    
    # Device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\nDevice utilisé: {device}")
    
    # Charger les données
    print(f"\nChargement des données {aug_text}...")
    train_loader, test_loader = load_data(batch_size, augmentation)
    
    # Créer le modèle
    model = CNN(num_classes=10)
    model = model.to(device)
    
    print(f"\nNombre de paramètres: {count_parameters(model):,}")
    print(f"\nArchitecture du modèle:")
    print(model)
    
    # Loss et optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=3)
    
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
        
        # Ajuster le learning rate
        scheduler.step(test_loss)
        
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
    model_path = f'../models/cnn_model{suffix}.pth'
    torch.save({
        'model_state_dict': model.state_dict(),
        'test_accuracy': test_acc,
        'num_parameters': count_parameters(model),
        'training_time': training_time,
        'augmentation': augmentation
    }, model_path)
    print(f"\nModèle sauvegardé: {model_path}")
    
    # Sauvegarder l'historique
    history_path = f'../models/cnn_history{suffix}.json'
    with open(history_path, 'w') as f:
        json.dump(history, f, indent=2)
    print(f"Historique sauvegardé: {history_path}")
    
    # Visualisations
    print("\nGénération des visualisations...")
    plot_training_history(history, augmentation)
    plot_confusion_matrix(labels, predictions, augmentation)
    visualize_feature_maps(model, test_loader, device)
    
    print("\n" + "=" * 60)
    print("Entraînement terminé avec succès!")
    print("=" * 60)
    
    return model, history, test_acc

if __name__ == "__main__":
    # Entraîner sans augmentation
    print("\n### ENTRAÎNEMENT SANS AUGMENTATION ###\n")
    model1, history1, acc1 = train_cnn(epochs=15, augmentation=False)
    
    # Entraîner avec augmentation
    print("\n\n### ENTRAÎNEMENT AVEC AUGMENTATION ###\n")
    model2, history2, acc2 = train_cnn(epochs=15, augmentation=True)
    
    # Comparaison
    print("\n" + "=" * 60)
    print("COMPARAISON DES RÉSULTATS")
    print("=" * 60)
    print(f"Précision sans augmentation: {acc1:.2f}%")
    print(f"Précision avec augmentation: {acc2:.2f}%")
    print(f"Amélioration: {acc2 - acc1:.2f}%")
