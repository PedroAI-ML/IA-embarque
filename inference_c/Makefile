# Makefile pour la compilation du moteur d'inférence C
# Compatible Linux et Raspberry Pi

CC = gcc
CFLAGS = -Wall -Wextra -O3 -std=c11 -march=native
LDFLAGS = -lm

# Répertoires
SRC_DIR = .
BUILD_DIR = build
BIN_DIR = bin

# Fichiers sources
SOURCES = neural_network.c main.c
OBJECTS = $(SOURCES:%.c=$(BUILD_DIR)/%.o)
TARGET = $(BIN_DIR)/mnist_inference

# Compilation avec OpenCV (pour la caméra)
OPENCV_CFLAGS = $(shell pkg-config --cflags opencv4 2>/dev/null || pkg-config --cflags opencv)
OPENCV_LIBS = $(shell pkg-config --libs opencv4 2>/dev/null || pkg-config --libs opencv)

# Cible par défaut
all: directories $(TARGET)

# Créer les répertoires nécessaires
directories:
	@mkdir -p $(BUILD_DIR)
	@mkdir -p $(BIN_DIR)

# Compilation de l'exécutable
$(TARGET): $(OBJECTS)
	@echo "Linking $@..."
	$(CC) $(OBJECTS) -o $@ $(LDFLAGS)
	@echo "Build successful!"

# Compilation des objets
$(BUILD_DIR)/%.o: $(SRC_DIR)/%.c
	@echo "Compiling $<..."
	$(CC) $(CFLAGS) -c $< -o $@

# Compilation avec OpenCV pour la caméra (optionnel)
camera: directories
	@echo "Building with OpenCV support..."
	$(CC) $(CFLAGS) $(OPENCV_CFLAGS) -c $(SRC_DIR)/neural_network.c -o $(BUILD_DIR)/neural_network.o
	$(CC) $(CFLAGS) $(OPENCV_CFLAGS) -c $(SRC_DIR)/main_camera.c -o $(BUILD_DIR)/main_camera.o 2>/dev/null || \
	echo "main_camera.c not found, skipping camera build"
	$(CC) $(BUILD_DIR)/neural_network.o $(BUILD_DIR)/main_camera.o -o $(BIN_DIR)/mnist_camera $(LDFLAGS) $(OPENCV_LIBS) 2>/dev/null || \
	echo "Camera build failed - OpenCV may not be installed"

# Nettoyage
clean:
	@echo "Cleaning build files..."
	rm -rf $(BUILD_DIR) $(BIN_DIR)
	@echo "Clean complete!"

# Rebuild
rebuild: clean all

# Test
test: $(TARGET)
	@echo "Running tests..."
	@if [ -f ../models/mlp_model_weights.txt ]; then \
		echo "Testing with MLP weights..."; \
		$(TARGET) ../models/mlp_model_weights.txt; \
	else \
		echo "Weights file not found. Please train the model first."; \
	fi

# Benchmark
benchmark: $(TARGET)
	@echo "Running benchmark..."
	$(TARGET) ../models/mlp_model_weights.txt

# Installation sur Raspberry Pi
install:
	@echo "Installing on Raspberry Pi..."
	cp $(TARGET) /usr/local/bin/
	@echo "Installation complete!"

# Cross-compilation pour Raspberry Pi (depuis une machine x86)
cross-pi:
	@echo "Cross-compiling for Raspberry Pi..."
	arm-linux-gnueabihf-gcc $(CFLAGS) -c neural_network.c -o $(BUILD_DIR)/neural_network.o
	arm-linux-gnueabihf-gcc $(CFLAGS) -c main.c -o $(BUILD_DIR)/main.o
	arm-linux-gnueabihf-gcc $(OBJECTS) -o $(BIN_DIR)/mnist_inference_pi $(LDFLAGS)
	@echo "Cross-compilation complete!"

# Informations
info:
	@echo "=== Build Information ==="
	@echo "Compiler: $(CC)"
	@echo "Flags: $(CFLAGS)"
	@echo "Sources: $(SOURCES)"
	@echo "Target: $(TARGET)"
	@echo "========================="

# Aide
help:
	@echo "Makefile for MNIST Inference Engine"
	@echo ""
	@echo "Available targets:"
	@echo "  all       - Build the inference engine (default)"
	@echo "  camera    - Build with camera support (requires OpenCV)"
	@echo "  clean     - Remove build files"
	@echo "  rebuild   - Clean and build"
	@echo "  test      - Run basic tests"
	@echo "  benchmark - Run performance benchmark"
	@echo "  install   - Install to /usr/local/bin (requires sudo)"
	@echo "  cross-pi  - Cross-compile for Raspberry Pi"
	@echo "  info      - Show build information"
	@echo "  help      - Show this help message"

.PHONY: all directories clean rebuild test benchmark install cross-pi info help camera
