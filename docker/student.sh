#!/bin/bash
# Script pour lancer et accéder au conteneur Docker

CONTAINER_NAME="student_gpu_projet_mnist"

# Vérifier si le conteneur existe
if [ ! "$(docker ps -a -q -f name=$CONTAINER_NAME)" ]; then
    echo "Le conteneur n'existe pas. Construction en cours..."
    docker-compose up -d --build
else
    # Vérifier si le conteneur est en cours d'exécution
    if [ ! "$(docker ps -q -f name=$CONTAINER_NAME)" ]; then
        echo "Démarrage du conteneur..."
        docker start $CONTAINER_NAME
    fi
fi

# Accéder au conteneur
echo "Accès au conteneur $CONTAINER_NAME..."
docker exec -it $CONTAINER_NAME /bin/bash
