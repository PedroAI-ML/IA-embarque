#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "neural_network.h"

// Fonction pour charger une image BMP 28x28 en niveaux de gris
float* load_bmp_image(const char* filename) {
    FILE* file = fopen(filename, "rb");
    if (file == NULL) {
        printf("Erreur: impossible d'ouvrir %s\n", filename);
        return NULL;
    }
    
    // Lire le header BMP (54 bytes)
    unsigned char header[54];
    fread(header, sizeof(unsigned char), 54, file);
    
    // Vérifier que c'est bien un BMP
    if (header[0] != 'B' || header[1] != 'M') {
        printf("Erreur: %s n'est pas un fichier BMP valide\n", filename);
        fclose(file);
        return NULL;
    }
    
    // Extraire les dimensions
    int width = *(int*)&header[18];
    int height = *(int*)&header[22];
    
    printf("Dimensions de l'image: %dx%d\n", width, height);
    
    // Vérifier les dimensions
    if (width != 28 || height != 28) {
        printf("Attention: l'image devrait être 28x28 pixels\n");
    }
    
    // Allouer la mémoire pour l'image
    float* image = (float*)malloc(784 * sizeof(float));
    
    // Lire les pixels (BMP stocke de bas en haut)
    // Pour une image 8 bits en niveaux de gris
    int row_padded = (width * 3 + 3) & (~3);  // Alignement sur 4 bytes
    unsigned char* row = (unsigned char*)malloc(row_padded);
    
    for (int i = height - 1; i >= 0; i--) {
        fread(row, sizeof(unsigned char), row_padded, file);
        for (int j = 0; j < width; j++) {
            // Prendre le premier canal (images en niveaux de gris, RGB identiques)
            int pixel_idx = i * width + j;
            unsigned char pixel_value = row[j * 3];  // Format BGR
            
            // Normaliser entre 0 et 1
            image[pixel_idx] = pixel_value / 255.0f;
        }
    }
    
    free(row);
    fclose(file);
    
    return image;
}

// Fonction pour charger une image depuis un fichier texte simple
float* load_image_from_txt(const char* filename) {
    FILE* file = fopen(filename, "r");
    if (file == NULL) {
        printf("Erreur: impossible d'ouvrir %s\n", filename);
        return NULL;
    }
    
    float* image = (float*)malloc(784 * sizeof(float));
    
    for (int i = 0; i < 784; i++) {
        if (fscanf(file, "%f", &image[i]) != 1) {
            printf("Erreur de lecture à l'index %d\n", i);
            free(image);
            fclose(file);
            return NULL;
        }
    }
    
    fclose(file);
    return image;
}

// Fonction pour afficher une image en ASCII art
void print_image_ascii(float* image, int width, int height) {
    const char* chars = " .:-=+*#%@";
    int num_chars = strlen(chars);
    
    printf("\n");
    for (int i = 0; i < height; i++) {
        for (int j = 0; j < width; j++) {
            int idx = i * width + j;
            int char_idx = (int)(image[idx] * (num_chars - 1));
            printf("%c%c", chars[char_idx], chars[char_idx]);
        }
        printf("\n");
    }
    printf("\n");
}

// Benchmark d'inférence
void benchmark_inference(NeuralNetwork* nn, float* input, int num_iterations) {
    printf("\n=== Benchmark d'inférence ===\n");
    printf("Nombre d'itérations: %d\n", num_iterations);
    
    clock_t start = clock();
    
    for (int i = 0; i < num_iterations; i++) {
        int prediction = predict(nn, input);
        (void)prediction;  // Éviter le warning unused
    }
    
    clock_t end = clock();
    double total_time = ((double)(end - start)) / CLOCKS_PER_SEC * 1000.0;  // en ms
    double avg_time = total_time / num_iterations;
    
    printf("Temps total: %.2f ms\n", total_time);
    printf("Temps moyen par inférence: %.4f ms\n", avg_time);
    printf("FPS théorique: %.2f\n", 1000.0 / avg_time);
    printf("============================\n\n");
}

int main(int argc, char* argv[]) {
    printf("======================================\n");
    printf("    MNIST DIGIT RECOGNITION - C      \n");
    printf("======================================\n\n");
    
    // Vérifier les arguments
    if (argc < 2) {
        printf("Usage: %s <weights_file> [image_file]\n", argv[0]);
        printf("Exemple: %s ../models/mlp_model_weights.txt test_image.txt\n", argv[0]);
        return 1;
    }
    
    const char* weights_file = argv[1];
    
    // Créer le réseau (architecture MLP: 784 -> 256 -> 128 -> 10)
    printf("Création du réseau de neurones...\n");
    NeuralNetwork* nn = create_network(3, 784);
    
    // Charger les poids
    printf("Chargement des poids depuis %s...\n", weights_file);
    if (load_weights_from_file(nn, weights_file) != 0) {
        printf("Erreur lors du chargement des poids\n");
        free_network(nn);
        return 1;
    }
    
    // Afficher les informations du réseau
    print_network_info(nn);
    
    // Test avec une image
    if (argc >= 3) {
        const char* image_file = argv[2];
        printf("Chargement de l'image depuis %s...\n", image_file);
        
        float* image = NULL;
        
        // Détecter le type de fichier par l'extension
        if (strstr(image_file, ".bmp") != NULL) {
            image = load_bmp_image(image_file);
        } else {
            image = load_image_from_txt(image_file);
        }
        
        if (image == NULL) {
            printf("Erreur lors du chargement de l'image\n");
            free_network(nn);
            return 1;
        }
        
        // Afficher l'image
        printf("Visualisation de l'image:\n");
        print_image_ascii(image, 28, 28);
        
        // Faire la prédiction
        printf("Prédiction en cours...\n");
        
        clock_t start = clock();
        float* output = forward_pass(nn, image);
        clock_t end = clock();
        
        double inference_time = ((double)(end - start)) / CLOCKS_PER_SEC * 1000.0;
        
        // Trouver la classe prédite
        int predicted_class = 0;
        float max_prob = output[0];
        
        printf("\nProbabilités de sortie:\n");
        for (int i = 0; i < 10; i++) {
            printf("Classe %d: %.4f ", i, output[i]);
            if (output[i] > max_prob) {
                max_prob = output[i];
                predicted_class = i;
            }
            if (i == predicted_class) {
                printf(" <-- PREDICTION");
            }
            printf("\n");
        }
        
        printf("\n");
        printf("======================================\n");
        printf("   CHIFFRE PRÉDIT: %d (confiance: %.2f%%)\n", predicted_class, max_prob * 100);
        printf("======================================\n");
        printf("Temps d'inférence: %.4f ms\n\n", inference_time);
        
        // Benchmark
        benchmark_inference(nn, image, 1000);
        
        free(output);
        free(image);
    } else {
        printf("Aucune image fournie. Test avec une image aléatoire...\n");
        
        // Créer une image de test aléatoire
        float* test_image = (float*)malloc(784 * sizeof(float));
        for (int i = 0; i < 784; i++) {
            test_image[i] = (float)rand() / RAND_MAX;
        }
        
        int prediction = predict(nn, test_image);
        printf("Prédiction sur image aléatoire: %d\n", prediction);
        
        // Benchmark
        benchmark_inference(nn, test_image, 1000);
        
        free(test_image);
    }
    
    // Libérer la mémoire
    free_network(nn);
    
    printf("Programme terminé avec succès!\n");
    return 0;
}
