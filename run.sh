#!/usr/bin/env bash
# Compila, treina e testa a MLP. Uso: ./run.sh
set -euo pipefail
cd "$(dirname "$0")"

FLAGS=(-std=c++20 -O3 -march=native -fopenmp -Iinclude)

echo "== compilando =="
g++ "${FLAGS[@]}" src/train.cpp -o train
g++ "${FLAGS[@]}" src/test.cpp -o test

echo "== treinando =="
stdbuf -oL ./train < inputs/in_train.txt | tee treino.log

echo "== testando =="
./test < inputs/in_test.txt | tee resultado.txt
