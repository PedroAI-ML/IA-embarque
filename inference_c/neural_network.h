#ifndef NEURAL_NETWORK_H
#define NEURAL_NETWORK_H

#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>
#include <time.h>

// Structures pour le réseau de neurones

typedef struct {
    int input_size;
    int output_size;
    float** weights;    // Matrice [output_size][input_size]
    float* biases;      // Vecteur [output_size]
} Layer;

typedef struct {
    int num_layers;
    Layer* layers;
    int input_size;
    int output_size;
} NeuralNetwork;

// Fonctions d'activation
float relu(float x);
void relu_array(float* array, int size);
float* softmax(float* input, int size);

// Gestion du réseau
NeuralNetwork* create_network(int num_layers, int input_size);
void free_network(NeuralNetwork* nn);
int load_weights_from_file(NeuralNetwork* nn, const char* filename);

// Forward pass
float* forward_pass(NeuralNetwork* nn, float* input);
int predict(NeuralNetwork* nn, float* input);

// Utilitaires
void print_network_info(NeuralNetwork* nn);
void print_array(float* array, int size, const char* name);

// Allocation/libération de mémoire pour les couches
Layer* create_layer(int input_size, int output_size);
void free_layer(Layer* layer);

#endif // NEURAL_NETWORK_H
