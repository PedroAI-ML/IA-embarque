"""
Utilitaires pour le prétraitement des images personnalisées
Convertit les images Paint en format MNIST (28x28, niveaux de gris)
"""

import cv2
import numpy as np
import os
from PIL import Image
import matplotlib.pyplot as plt

def preprocess_digit_image(image_path, output_size=(28, 28), show_steps=False):
    """
    Prétraite une image de chiffre manuscrit pour la convertir au format MNIST
    
    Args:
        image_path: chemin vers l'image source
        output_size: taille de sortie (28, 28 par défaut)
        show_steps: afficher les étapes de prétraitement
    
    Returns:
        image normalisée au format MNIST
    """
    # Charger l'image
    img = cv2.imread(image_path)
    if img is None:
        print(f"Erreur: impossible de charger {image_path}")
        return None
    
    original = img.copy()
    
    # Convertir en niveaux de gris
    if len(img.shape) == 3:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    else:
        gray = img
    
    # Inverser si nécessaire (fond blanc -> fond noir)
    if np.mean(gray) > 127:
        gray = 255 - gray
    
    # Binarisation adaptative
    binary = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
        cv2.THRESH_BINARY, 11, 2
    )
    
    # Trouver les contours
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    if len(contours) == 0:
        print(f"Attention: aucun contour trouvé dans {image_path}")
        cropped = binary
    else:
        # Trouver le plus grand contour (le chiffre)
        largest_contour = max(contours, key=cv2.contourArea)
        x, y, w, h = cv2.boundingRect(largest_contour)
        
        # Ajouter une marge
        margin = int(max(w, h) * 0.1)
        x = max(0, x - margin)
        y = max(0, y - margin)
        w = min(binary.shape[1] - x, w + 2 * margin)
        h = min(binary.shape[0] - y, h + 2 * margin)
        
        # Rogner l'image
        cropped = binary[y:y+h, x:x+w]
    
    # Redimensionner en gardant le ratio
    height, width = cropped.shape
    
    # Créer une image carrée avec padding
    if height > width:
        pad_width = (height - width) // 2
        padded = cv2.copyMakeBorder(cropped, 0, 0, pad_width, pad_width, 
                                    cv2.BORDER_CONSTANT, value=0)
    else:
        pad_height = (width - height) // 2
        padded = cv2.copyMakeBorder(cropped, pad_height, pad_height, 0, 0, 
                                    cv2.BORDER_CONSTANT, value=0)
    
    # Redimensionner à 20x20
    resized = cv2.resize(padded, (20, 20), interpolation=cv2.INTER_AREA)
    
    # Centrer dans une image 28x28 (comme MNIST)
    mnist_img = np.zeros((28, 28), dtype=np.uint8)
    mnist_img[4:24, 4:24] = resized
    
    # Appliquer un léger flou pour lisser
    mnist_img = cv2.GaussianBlur(mnist_img, (3, 3), 0)
    
    # Normaliser entre 0 et 1
    normalized = mnist_img.astype(np.float32) / 255.0
    
    if show_steps:
        fig, axes = plt.subplots(2, 3, figsize=(12, 8))
        axes = axes.ravel()
        
        axes[0].imshow(cv2.cvtColor(original, cv2.COLOR_BGR2RGB))
        axes[0].set_title('Original')
        axes[0].axis('off')
        
        axes[1].imshow(gray, cmap='gray')
        axes[1].set_title('Niveaux de gris')
        axes[1].axis('off')
        
        axes[2].imshow(binary, cmap='gray')
        axes[2].set_title('Binarisée')
        axes[2].axis('off')
        
        axes[3].imshow(cropped, cmap='gray')
        axes[3].set_title('Rognée')
        axes[3].axis('off')
        
        axes[4].imshow(padded, cmap='gray')
        axes[4].set_title('Carrée')
        axes[4].axis('off')
        
        axes[5].imshow(normalized, cmap='gray')
        axes[5].set_title('Format MNIST 28x28')
        axes[5].axis('off')
        
        plt.tight_layout()
        plt.show()
    
    return normalized

def batch_preprocess_directory(input_dir, output_dir, format='txt'):
    """
    Prétraite tous les chiffres d'un répertoire
    
    Args:
        input_dir: répertoire contenant les images sources
        output_dir: répertoire de sortie
        format: 'txt', 'bmp', ou 'npy'
    """
    os.makedirs(output_dir, exist_ok=True)
    
    image_extensions = ['.png', '.jpg', '.jpeg', '.bmp']
    processed_count = 0
    
    print(f"Traitement des images dans {input_dir}...")
    
    for filename in os.listdir(input_dir):
        file_ext = os.path.splitext(filename)[1].lower()
        
        if file_ext not in image_extensions:
            continue
        
        input_path = os.path.join(input_dir, filename)
        base_name = os.path.splitext(filename)[0]
        
        # Prétraiter l'image
        processed_img = preprocess_digit_image(input_path)
        
        if processed_img is None:
            continue
        
        # Sauvegarder selon le format
        if format == 'txt':
            output_path = os.path.join(output_dir, f"{base_name}.txt")
            np.savetxt(output_path, processed_img.flatten(), fmt='%.6f')
        elif format == 'bmp':
            output_path = os.path.join(output_dir, f"{base_name}.bmp")
            img_uint8 = (processed_img * 255).astype(np.uint8)
            cv2.imwrite(output_path, img_uint8)
        elif format == 'npy':
            output_path = os.path.join(output_dir, f"{base_name}.npy")
            np.save(output_path, processed_img)
        
        processed_count += 1
        print(f"  Traité: {filename} -> {os.path.basename(output_path)}")
    
    print(f"\nTraitement terminé: {processed_count} images prétraitées")

def visualize_preprocessed_digits(directory, n_samples=10):
    """Visualise quelques chiffres prétraités"""
    files = [f for f in os.listdir(directory) if f.endswith('.txt') or f.endswith('.npy')]
    
    if len(files) == 0:
        print(f"Aucun fichier trouvé dans {directory}")
        return
    
    n_samples = min(n_samples, len(files))
    
    fig, axes = plt.subplots(2, 5, figsize=(12, 6))
    axes = axes.ravel()
    
    for i in range(n_samples):
        file_path = os.path.join(directory, files[i])
        
        if files[i].endswith('.txt'):
            img = np.loadtxt(file_path).reshape(28, 28)
        else:
            img = np.load(file_path)
        
        axes[i].imshow(img, cmap='gray')
        axes[i].set_title(os.path.splitext(files[i])[0])
        axes[i].axis('off')
    
    plt.tight_layout()
    plt.savefig('../docs/preprocessed_samples.png', dpi=150)
    print("Échantillons sauvegardés dans docs/preprocessed_samples.png")
    plt.show()

def main():
    """Exemple d'utilisation"""
    print("=" * 60)
    print("PRÉTRAITEMENT DES CHIFFRES MANUSCRITS")
    print("=" * 60)
    
    # Test sur une image unique
    test_image = "../data/custom_digits/test_digit.png"
    if os.path.exists(test_image):
        print(f"\nTest sur {test_image}...")
        processed = preprocess_digit_image(test_image, show_steps=True)
        if processed is not None:
            print("Prétraitement réussi!")
    
    # Traitement par batch
    input_dir = "../data/custom_digits/raw"
    output_dir = "../data/custom_digits/processed"
    
    if os.path.exists(input_dir):
        print(f"\nTraitement du répertoire {input_dir}...")
        batch_preprocess_directory(input_dir, output_dir, format='txt')
        
        # Visualiser
        visualize_preprocessed_digits(output_dir)
    else:
        print(f"\nCréez le répertoire {input_dir} et ajoutez vos images de chiffres manuscrits")
        print("Format recommandé: PNG ou BMP, fond blanc, chiffre noir")

if __name__ == "__main__":
    main()
