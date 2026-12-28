# Registro de experimentos: MLP para dígitos

Rede 784-128-10 (execuções 11 e 12: 784-256-10), gradiente descendente com o conjunto de treino inteiro (1 atualização por época).

## Resultados

| # | Ativações (oculta + saída) | Perda | Épocas | Taxa | Treino / teste | Erro final (treino) | Acurácia (teste) |
|---|---|---|---|---|---|---|---|
| 1 | Tanh + sigmoid | entropia cruzada | 500 | 2.5 | 1000 / 41000 | não anotado | 88,04% |
| 2 | ReLU + sigmoid | entropia cruzada | 500 | 0.1 | 1000 / 41000 | não anotado | 89,14% |
| 3 | ReLU + sigmoid | entropia cruzada | 500 | não confirmada | 1000 / 41000 | 0,166 (informado como erro quadrático) | 89,05% |
| 4 | ReLU + linear | erro quadrático | 500 | 0,2 | 10000 / 32000 | 0,00814 | **94,05%** |
| 5 | ReLU + linear | erro quadrático | 500 | 0,2 | 33601 / 8399 | 0,00832 | **94,24%** |
| 6 | ReLU + linear | erro quadrático | 1500 | 0,2 | 33601 / 8399 | 0,00596 | **95,93%** |
| 7 | ReLU + softmax | entropia cruzada | 500 | 0,2 | 33601 / 8399 | 0,02313 (CE/10) | 92,96% |
| 8 | ReLU + softmax | entropia cruzada | 500 | 0,5 | 33601 / 8399 | 0,01272 (CE/10) | **95,56%** |
| 9 | ReLU + softmax | entropia cruzada | 500 | 1 | 33601 / 8399 | 0,00760 (CE/10) | **96,36%** |
| 10 | ReLU + softmax | entropia cruzada | 1500 | 1 | 33601 / 8399 | 0,00205 (CE/10) | **96,89%** |
| 11 | ReLU + softmax (256 neurônios) | entropia cruzada | 500 | 1 | 33601 / 8399 | 0,00649 (CE/10) | **96,89%** |
| 12 | ReLU + softmax (256 neurônios) | entropia cruzada | 1000 | 1 | 33601 / 8399 | 0,00281 (CE/10) | **97,46%** |

