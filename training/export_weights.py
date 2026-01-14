"""
Export des poids des modèles vers un format lisible en C
Séance 3 - Préparation pour l'inférence en C
"""

import torch
import numpy as np
import json
import os

def export_mlp_weights_txt(model_path, output_dir='../models'):
    """
    Exporte les poids du MLP au format texte pour la lecture en C
    Format: un poids par ligne, organisé par couche
    """
    print(f"Chargement du modèle depuis {model_path}...")
    checkpoint = torch.load(model_path, map_location='cpu')
    state_dict = checkpoint['model_state_dict']
    
    # Récupérer l'architecture
    architecture = checkpoint.get('architecture', {
        'input_size': 784,
        'hidden_sizes': [256, 128],
        'num_classes': 10
    })
    
    print(f"Architecture: {architecture}")
    
    # Créer le répertoire de sortie
    os.makedirs(output_dir, exist_ok=True)
    
    # Extraire les couches
    layers = []
    layer_idx = 0
    
    while f'network.{layer_idx}.weight' in state_dict:
        weight_key = f'network.{layer_idx}.weight'
        bias_key = f'network.{layer_idx}.bias'
        
        if weight_key in state_dict:
            weights = state_dict[weight_key].numpy()
            biases = state_dict[bias_key].numpy()
            
            layers.append({
                'weights': weights,
                'biases': biases,
                'input_size': weights.shape[1],
                'output_size': weights.shape[0]
            })
            
            print(f"Couche {len(layers)}: {weights.shape[1]} -> {weights.shape[0]}")
        
        layer_idx += 3  # Skip ReLU et Dropout
    
    # Export au format texte
    base_name = os.path.basename(model_path).replace('.pth', '')
    txt_path = os.path.join(output_dir, f'{base_name}_weights.txt')
    
    with open(txt_path, 'w') as f:
        # Header avec l'architecture
        f.write(f"# MLP Architecture\n")
        f.write(f"# Number of layers: {len(layers)}\n")
        f.write(f"# Layer sizes: {architecture['input_size']}")
        for layer in layers:
            f.write(f" -> {layer['output_size']}")
        f.write("\n\n")
        
        # Export de chaque couche
        for i, layer in enumerate(layers):
            f.write(f"# Layer {i+1}: {layer['input_size']} -> {layer['output_size']}\n")
            f.write(f"LAYER {i+1}\n")
            f.write(f"{layer['input_size']} {layer['output_size']}\n")
            
            # Weights (row-major order)
            f.write("WEIGHTS\n")
            for row in layer['weights']:
                for val in row:
                    f.write(f"{val:.8f}\n")
            
            # Biases
            f.write("BIASES\n")
            for val in layer['biases']:
                f.write(f"{val:.8f}\n")
            
            f.write("\n")
    
    print(f"Poids exportés au format texte: {txt_path}")
    
    # Export des métadonnées en JSON
    metadata_path = os.path.join(output_dir, f'{base_name}_metadata.json')
    metadata = {
        'architecture': architecture,
        'num_layers': len(layers),
        'layer_sizes': [architecture['input_size']] + [layer['output_size'] for layer in layers],
        'total_parameters': sum(layer['weights'].size + layer['biases'].size for layer in layers),
        'test_accuracy': checkpoint.get('test_accuracy', 0.0)
    }
    
    with open(metadata_path, 'w') as f:
        json.dump(metadata, f, indent=2)
    
    print(f"Métadonnées exportées: {metadata_path}")
    
    return layers, metadata

def export_mlp_weights_c_header(model_path, output_dir='../inference_c'):
    """
    Exporte les poids du MLP comme un fichier header C
    Pratique pour l'inclusion directe dans le code C
    """
    print(f"\nGénération du header C pour {model_path}...")
    checkpoint = torch.load(model_path, map_location='cpu')
    state_dict = checkpoint['model_state_dict']
    
    # Extraire les couches
    layers = []
    layer_idx = 0
    
    while f'network.{layer_idx}.weight' in state_dict:
        weight_key = f'network.{layer_idx}.weight'
        bias_key = f'network.{layer_idx}.bias'
        
        if weight_key in state_dict:
            weights = state_dict[weight_key].numpy()
            biases = state_dict[bias_key].numpy()
            layers.append({'weights': weights, 'biases': biases})
        
        layer_idx += 3
    
    # Créer le fichier header
    os.makedirs(output_dir, exist_ok=True)
    base_name = os.path.basename(model_path).replace('.pth', '')
    header_path = os.path.join(output_dir, 'model_weights.h')
    
    with open(header_path, 'w') as f:
        f.write("#ifndef MODEL_WEIGHTS_H\n")
        f.write("#define MODEL_WEIGHTS_H\n\n")
        
        # Définitions
        f.write(f"#define NUM_LAYERS {len(layers)}\n")
        f.write(f"#define INPUT_SIZE {layers[0]['weights'].shape[1]}\n")
        for i, layer in enumerate(layers):
            f.write(f"#define LAYER{i+1}_INPUT {layer['weights'].shape[1]}\n")
            f.write(f"#define LAYER{i+1}_OUTPUT {layer['weights'].shape[0]}\n")
        f.write("\n")
        
        # Arrays de poids
        for i, layer in enumerate(layers):
            # Weights
            f.write(f"static const float layer{i+1}_weights[LAYER{i+1}_OUTPUT][LAYER{i+1}_INPUT] = {{\n")
            for row in layer['weights']:
                f.write("    {")
                f.write(", ".join(f"{val:.8f}f" for val in row))
                f.write("},\n")
            f.write("};\n\n")
            
            # Biases
            f.write(f"static const float layer{i+1}_biases[LAYER{i+1}_OUTPUT] = {{\n    ")
            f.write(", ".join(f"{val:.8f}f" for val in layer['biases']))
            f.write("\n};\n\n")
        
        f.write("#endif // MODEL_WEIGHTS_H\n")
    
    print(f"Header C généré: {header_path}")
    return header_path

def export_cnn_weights_txt(model_path, output_dir='../models'):
    """
    Exporte les poids du CNN au format texte
    Format plus complexe incluant les filtres de convolution
    """
    print(f"\nChargement du CNN depuis {model_path}...")
    checkpoint = torch.load(model_path, map_location='cpu')
    state_dict = checkpoint['model_state_dict']
    
    os.makedirs(output_dir, exist_ok=True)
    base_name = os.path.basename(model_path).replace('.pth', '')
    txt_path = os.path.join(output_dir, f'{base_name}_weights.txt')
    
    with open(txt_path, 'w') as f:
        f.write("# CNN Architecture\n")
        f.write("# Format: CONV layers, then FC layers\n\n")
        
        # Export des couches convolutives
        for conv_name in ['conv1', 'conv2', 'conv3']:
            if f'{conv_name}.weight' in state_dict:
                weights = state_dict[f'{conv_name}.weight'].numpy()
                biases = state_dict[f'{conv_name}.bias'].numpy()
                
                f.write(f"# {conv_name.upper()}\n")
                f.write(f"CONV {conv_name}\n")
                f.write(f"# Shape: {weights.shape} (out_channels, in_channels, kernel_h, kernel_w)\n")
                f.write(f"{weights.shape[0]} {weights.shape[1]} {weights.shape[2]} {weights.shape[3]}\n")
                
                f.write("WEIGHTS\n")
                for val in weights.flatten():
                    f.write(f"{val:.8f}\n")
                
                f.write("BIASES\n")
                for val in biases:
                    f.write(f"{val:.8f}\n")
                f.write("\n")
        
        # Export des couches fully connected
        for fc_name in ['fc1', 'fc2']:
            if f'{fc_name}.weight' in state_dict:
                weights = state_dict[f'{fc_name}.weight'].numpy()
                biases = state_dict[f'{fc_name}.bias'].numpy()
                
                f.write(f"# {fc_name.upper()}\n")
                f.write(f"FC {fc_name}\n")
                f.write(f"{weights.shape[1]} {weights.shape[0]}\n")
                
                f.write("WEIGHTS\n")
                for val in weights.flatten():
                    f.write(f"{val:.8f}\n")
                
                f.write("BIASES\n")
                for val in biases:
                    f.write(f"{val:.8f}\n")
                f.write("\n")
    
    print(f"Poids CNN exportés: {txt_path}")
    
    # Métadonnées
    metadata_path = os.path.join(output_dir, f'{base_name}_metadata.json')
    total_params = sum(p.numel() for p in state_dict.values())
    metadata = {
        'model_type': 'CNN',
        'total_parameters': total_params,
        'test_accuracy': checkpoint.get('test_accuracy', 0.0)
    }
    
    with open(metadata_path, 'w') as f:
        json.dump(metadata, f, indent=2)
    
    print(f"Métadonnées CNN exportées: {metadata_path}")

def main():
    """Export tous les modèles disponibles"""
    print("=" * 60)
    print("EXPORT DES POIDS DES MODÈLES")
    print("=" * 60)
    
    models_to_export = [
        '../models/mlp_model.pth',
        '../models/mlp_model_aug.pth',
        '../models/cnn_model.pth',
        '../models/cnn_model_aug.pth'
    ]
    
    for model_path in models_to_export:
        if os.path.exists(model_path):
            print(f"\n{'='*60}")
            print(f"Export de {os.path.basename(model_path)}")
            print(f"{'='*60}")
            
            if 'mlp' in model_path:
                # Export MLP
                layers, metadata = export_mlp_weights_txt(model_path)
                export_mlp_weights_c_header(model_path)
            elif 'cnn' in model_path:
                # Export CNN
                export_cnn_weights_txt(model_path)
        else:
            print(f"\nAvertissement: {model_path} n'existe pas")
    
    print("\n" + "=" * 60)
    print("Export terminé avec succès!")
    print("=" * 60)
    print("\nFichiers générés:")
    print("- *_weights.txt : poids au format texte")
    print("- *_metadata.json : informations sur les modèles")
    print("- model_weights.h : header C pour le MLP")

if __name__ == "__main__":
    main()
