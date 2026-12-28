# MLP do zero em C++ para reconhecimento de dígitos

Perceptron multicamadas escrito em C++, sem bibliotecas de aprendizado de máquina, treinado para classificar dígitos manuscritos de 28×28 pixels. A álgebra de matrizes também é própria (`include/cMatrixpp.hpp`).

**Melhor resultado:** 97,46% de acurácia em 8399 imagens de teste (rede 784-256-10, ReLU + softmax).

![Dez exemplos de dígitos manuscritos do conjunto de dados](images/exemplos.png)

*Exemplos do conjunto de dados, ampliados de 28×28 pixels.*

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

Histórico completo das execuções. A rede tem uma camada oculta de 128 neurônios, exceto onde indicado, e não usa momentum.

| # | Ativações (oculta + saída) | Perda | Épocas | Taxa | Treino / teste | Erro final (treino) | Acurácia (teste) |
|---|---|---|---|---|---|---|---|
| 1 | Tanh + sigmoid | entropia cruzada | 500 | 2.5 | 1000 / 41000 | não anotado | 88,04% |
| 2 | ReLU + sigmoid | entropia cruzada | 500 | 0.1 | 1000 / 41000 | não anotado | 89,14% |
| 3 | ReLU + linear | erro quadrático | 500 | 0,2 | 10000 / 32000 | 0,00814 | **94,05%** |
| 4 | ReLU + linear | erro quadrático | 500 | 0,2 | 33601 / 8399 | 0,00832 | **94,24%** |
| 5 | ReLU + linear | erro quadrático | 1500 | 0,2 | 33601 / 8399 | 0,00596 | **95,93%** |
| 6 | ReLU + softmax | entropia cruzada | 500 | 0,2 | 33601 / 8399 | 0,02313 (CE/10) | 92,96% |
| 7 | ReLU + softmax | entropia cruzada | 500 | 0,5 | 33601 / 8399 | 0,01272 (CE/10) | **95,56%** |
| 8 | ReLU + softmax | entropia cruzada | 500 | 1 | 33601 / 8399 | 0,00760 (CE/10) | **96,36%** |
| 9 | ReLU + softmax | entropia cruzada | 1500 | 1 | 33601 / 8399 | 0,00205 (CE/10) | **96,89%** |
| 10 | ReLU + softmax (256 neurônios) | entropia cruzada | 500 | 1 | 33601 / 8399 | 0,00649 (CE/10) | **96,89%** |
| 11 | ReLU + softmax (256 neurônios) | entropia cruzada | 1000 | 1 | 33601 / 8399 | 0,00281 (CE/10) | **97,46%** |

Ao comparar as execuções:

- A divisão entre treino e teste mudou: só as execuções 4 a 11 usam o mesmo conjunto de teste.
- O erro de treino só é comparável dentro do mesmo tipo de perda. CE/10 é a entropia cruzada média por amostra dividida por 10.
- Nas execuções com saída sigmoid (1 e 2), o `backward` usa o gradiente do erro quadrático, embora a perda impressa seja a entropia cruzada.

Os parâmetros foram escolhidos observando o próprio conjunto de teste, sem conjunto de validação, então esses números são um pouco otimistas.

## Próximos passos

- Mini-batches
- Conjunto de validação
- Aumento de dados
- Camadas convolucionais
