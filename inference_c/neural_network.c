#include "neural_network.h"

// Fonction d'activation ReLU
float relu(float x) {
    return (x > 0) ? x : 0;
}

void relu_array(float* array, int size) {
    for (int i = 0; i < size; i++) {
        array[i] = relu(array[i]);
    }
}

// Fonction Softmax
float* softmax(float* input, int size) {
    float* output = (float*)malloc(size * sizeof(float));
    float max_val = input[0];
    float sum = 0.0;
    
    // Trouver le max pour la stabilité numérique
    for (int i = 1; i < size; i++) {
        if (input[i] > max_val) {
            max_val = input[i];
        }
    }
    
    // Calculer exp(x - max) et la somme
    for (int i = 0; i < size; i++) {
        output[i] = exp(input[i] - max_val);
        sum += output[i];
    }
    
    // Normaliser
    for (int i = 0; i < size; i++) {
        output[i] /= sum;
    }
    
    return output;
}

// Créer une couche
Layer* create_layer(int input_size, int output_size) {
    Layer* layer = (Layer*)malloc(sizeof(Layer));
    layer->input_size = input_size;
    layer->output_size = output_size;
    
    // Allouer la matrice de poids
    layer->weights = (float**)malloc(output_size * sizeof(float*));
    for (int i = 0; i < output_size; i++) {
        layer->weights[i] = (float*)malloc(input_size * sizeof(float));
    }
    
    // Allouer le vecteur de biais
    layer->biases = (float*)malloc(output_size * sizeof(float));
    
    return layer;
}

// Libérer une couche
void free_layer(Layer* layer) {
    if (layer == NULL) return;
    
    for (int i = 0; i < layer->output_size; i++) {
        free(layer->weights[i]);
    }
    free(layer->weights);
    free(layer->biases);
    free(layer);
}

// Créer un réseau de neurones
NeuralNetwork* create_network(int num_layers, int input_size) {
    NeuralNetwork* nn = (NeuralNetwork*)malloc(sizeof(NeuralNetwork));
    nn->num_layers = num_layers;
    nn->input_size = input_size;
    nn->layers = (Layer*)malloc(num_layers * sizeof(Layer));
    
    return nn;
}

// Libérer un réseau de neurones
void free_network(NeuralNetwork* nn) {
    if (nn == NULL) return;
    
    for (int i = 0; i < nn->num_layers; i++) {
        for (int j = 0; j < nn->layers[i].output_size; j++) {
            free(nn->layers[i].weights[j]);
        }
        free(nn->layers[i].weights);
        free(nn->layers[i].biases);
    }
    free(nn->layers);
    free(nn);
}

// Charger les poids depuis un fichier texte
int load_weights_from_file(NeuralNetwork* nn, const char* filename) {
    FILE* file = fopen(filename, "r");
    if (file == NULL) {
        printf("Erreur: impossible d'ouvrir %s\n", filename);
        return -1;
    }
    
    char line[256];
    int current_layer = -1;
    int reading_weights = 0;
    int reading_biases = 0;
    int weight_idx = 0;
    int bias_idx = 0;
    
    while (fgets(line, sizeof(line), file)) {
        // Ignorer les commentaires
        if (line[0] == '#') continue;
        
        // Détecter une nouvelle couche
        if (strncmp(line, "LAYER", 5) == 0) {
            current_layer++;
            weight_idx = 0;
            bias_idx = 0;
            
            // Lire les dimensions
            if (fgets(line, sizeof(line), file)) {
                int input_size, output_size;
                sscanf(line, "%d %d", &input_size, &output_size);
                
                // Initialiser la couche
                nn->layers[current_layer].input_size = input_size;
                nn->layers[current_layer].output_size = output_size;
                nn->layers[current_layer].weights = (float**)malloc(output_size * sizeof(float*));
                for (int i = 0; i < output_size; i++) {
                    nn->layers[current_layer].weights[i] = (float*)malloc(input_size * sizeof(float));
                }
                nn->layers[current_layer].biases = (float*)malloc(output_size * sizeof(float));
                
                if (current_layer == nn->num_layers - 1) {
                    nn->output_size = output_size;
                }
            }
            continue;
        }
        
        // Détecter la section WEIGHTS
        if (strncmp(line, "WEIGHTS", 7) == 0) {
            reading_weights = 1;
            reading_biases = 0;
            continue;
        }
        
        // Détecter la section BIASES
        if (strncmp(line, "BIASES", 6) == 0) {
            reading_weights = 0;
            reading_biases = 1;
            continue;
        }
        
        // Lire les poids
        if (reading_weights && current_layer >= 0) {
            float value;
            if (sscanf(line, "%f", &value) == 1) {
                int output_idx = weight_idx / nn->layers[current_layer].input_size;
                int input_idx = weight_idx % nn->layers[current_layer].input_size;
                nn->layers[current_layer].weights[output_idx][input_idx] = value;
                weight_idx++;
            }
        }
        
        // Lire les biais
        if (reading_biases && current_layer >= 0) {
            float value;
            if (sscanf(line, "%f", &value) == 1) {
                nn->layers[current_layer].biases[bias_idx] = value;
                bias_idx++;
            }
        }
    }
    
    fclose(file);
    printf("Poids chargés avec succès depuis %s\n", filename);
    return 0;
}

// Forward pass à travers le réseau
float* forward_pass(NeuralNetwork* nn, float* input) {
    float* current_input = input;
    float* output = NULL;
    
    for (int layer_idx = 0; layer_idx < nn->num_layers; layer_idx++) {
        Layer* layer = &nn->layers[layer_idx];
        
        // Allouer la sortie de la couche
        output = (float*)malloc(layer->output_size * sizeof(float));
        
        // Multiplication matrice-vecteur + biais
        for (int i = 0; i < layer->output_size; i++) {
            output[i] = layer->biases[i];
            for (int j = 0; j < layer->input_size; j++) {
                output[i] += layer->weights[i][j] * current_input[j];
            }
        }
        
        // Libérer l'entrée précédente (sauf si c'est l'entrée initiale)
        if (layer_idx > 0) {
            free(current_input);
        }
        
        // Appliquer l'activation
        if (layer_idx < nn->num_layers - 1) {
            // ReLU pour les couches cachées
            relu_array(output, layer->output_size);
        } else {
            // Softmax pour la couche de sortie
            float* softmax_output = softmax(output, layer->output_size);
            free(output);
            output = softmax_output;
        }
        
        current_input = output;
    }
    
    return output;
}

// Prédire la classe d'une entrée
int predict(NeuralNetwork* nn, float* input) {
    float* output = forward_pass(nn, input);
    
    // Trouver l'indice de la valeur maximale
    int predicted_class = 0;
    float max_prob = output[0];
    
    for (int i = 1; i < nn->output_size; i++) {
        if (output[i] > max_prob) {
            max_prob = output[i];
            predicted_class = i;
        }
    }
    
    free(output);
    return predicted_class;
}

// Afficher les informations du réseau
void print_network_info(NeuralNetwork* nn) {
    printf("\n=== Information sur le réseau ===\n");
    printf("Nombre de couches: %d\n", nn->num_layers);
    printf("Taille d'entrée: %d\n", nn->input_size);
    printf("Taille de sortie: %d\n", nn->output_size);
    
    for (int i = 0; i < nn->num_layers; i++) {
        printf("Couche %d: %d -> %d\n", 
               i + 1, 
               nn->layers[i].input_size, 
               nn->layers[i].output_size);
    }
    
    // Compter le nombre total de paramètres
    long total_params = 0;
    for (int i = 0; i < nn->num_layers; i++) {
        long layer_params = nn->layers[i].input_size * nn->layers[i].output_size + 
                           nn->layers[i].output_size;
        total_params += layer_params;
    }
    printf("Nombre total de paramètres: %ld\n", total_params);
    printf("================================\n\n");
}

// Afficher un tableau
void print_array(float* array, int size, const char* name) {
    printf("%s: [", name);
    for (int i = 0; i < size; i++) {
        printf("%.4f", array[i]);
        if (i < size - 1) printf(", ");
    }
    printf("]\n");
}
