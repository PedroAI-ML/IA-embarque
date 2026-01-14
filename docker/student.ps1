# Script PowerShell pour accéder au conteneur Docker
# Usage: .\student.ps1

$CONTAINER_NAME = "student_gpu_projet_mnist"

Write-Host "Vérification du conteneur $CONTAINER_NAME..." -ForegroundColor Cyan

# Vérifier si le conteneur existe
$containerExists = docker ps -a --filter "name=$CONTAINER_NAME" --format "{{.Names}}"

if (-not $containerExists) {
    Write-Host "Le conteneur n'existe pas. Construction en cours..." -ForegroundColor Yellow
    docker-compose up -d --build
}
else {
    # Vérifier si le conteneur est en cours d'exécution
    $containerRunning = docker ps --filter "name=$CONTAINER_NAME" --format "{{.Names}}"
    
    if (-not $containerRunning) {
        Write-Host "Démarrage du conteneur..." -ForegroundColor Yellow
        docker start $CONTAINER_NAME
    }
}

Write-Host "Accès au conteneur $CONTAINER_NAME..." -ForegroundColor Green
docker exec -it $CONTAINER_NAME /bin/bash
