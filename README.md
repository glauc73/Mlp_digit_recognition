# MLP do zero em C++ para reconhecimento de dígitos

Perceptron multicamadas escrito em C++, sem bibliotecas de aprendizado de máquina, treinado para classificar dígitos manuscritos de 28×28 pixels. A álgebra de matrizes também é própria (`include/cMatrixpp.hpp`).

**Melhor resultado:** 97,46% de acurácia em 8399 imagens de teste (rede 784-256-10, ReLU + softmax).

## Recursos

- Ativações: sigmoid, ReLU, linear, tanh e softmax
- Perdas: erro quadrático, entropia cruzada binária e categórica
- Momentum e decaimento da taxa de aprendizado
- Salvamento e carregamento do modelo treinado
- Avaliação com acurácia, precisão, recall, especificidade e NPV por dígito

O treino usa o conjunto inteiro a cada época (sem mini-batches).

## Estrutura

```
include/
  cMatrixpp.hpp   biblioteca de matrizes
  mlp.hpp         camadas, rede e treino
  utils.h
src/
  train.cpp       treina e salva o modelo
  test.cpp        carrega o modelo e avalia
  datset.py       converte o CSV nos arquivos de entrada
images/           exemplos de dígitos
run.sh            compila, treina e testa
EXPERIMENTOS.md   registro das execuções
```

## Requisitos

- g++ com C++20 (testado com o GCC 16) e OpenMP
- Python 3 com `pandas`, `numpy`, `matplotlib` e `pillow`

## Como usar

1. Baixe o `train.csv` da competição [Digit Recognizer](https://www.kaggle.com/c/digit-recognizer) do Kaggle e coloque em `data/train.csv`.

2. Gere os arquivos de entrada (mesma proporção por dígito):

   ```bash
   python3 src/datset.py       # 80% treino, 20% teste (padrão)
   python3 src/datset.py 70    # 70% treino, 30% teste (ou 0.7)
   ```

3. Ajuste os parâmetros no cabeçalho de `inputs/in_train.txt` (veja abaixo).

4. Compile, treine e teste:

   ```bash
   ./run.sh
   ```

O modelo é salvo em `mlp_digit.bin`, o erro de cada época em `treino.log` e a avaliação em `resultado.txt`.

## Parâmetros

As seis primeiras linhas de `inputs/in_train.txt`:

| Linha | Significado | Valor no melhor resultado |
|---|---|---|
| 1 | entradas | 784 |
| 2 | saídas | 10 |
| 3 | amostras | 33601 |
| 4 | taxa de aprendizado | 1 |
| 5 | erro alvo | 0.00001 |
| 6 | máximo de épocas | 1000 |

O `datset.py` reescreve esse cabeçalho com os valores definidos nele (`eta`, `err`, `max_epochs`).

A arquitetura, as ativações e a perda são definidas em `src/train.cpp`.

## Resultados

Todas as execuções abaixo usam 33601 imagens de treino e 8399 de teste.

| Saída e perda | Neurônios ocultos | Épocas | Taxa | Acurácia |
|---|---|---|---|---|
| linear + erro quadrático | 128 | 500 | 0,2 | 94,24% |
| linear + erro quadrático | 128 | 1500 | 0,2 | 95,93% |
| softmax + entropia cruzada | 128 | 500 | 1 | 96,36% |
| softmax + entropia cruzada | 128 | 1500 | 1 | 96,89% |
| softmax + entropia cruzada | 256 | 500 | 1 | 96,89% |
| softmax + entropia cruzada | 256 | 1000 | 1 | **97,46%** |

A camada oculta usa ReLU em todas. O histórico completo está em [EXPERIMENTOS.md](EXPERIMENTOS.md).

Os parâmetros foram escolhidos observando o próprio conjunto de teste, sem conjunto de validação, então esses números são um pouco otimistas.

## Próximos passos

- Mini-batches
- Conjunto de validação
- Aumento de dados
- Camadas convolucionais
