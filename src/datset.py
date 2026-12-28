
import os
import sys

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

# uso: python3 src/datset.py [fracao_de_treino]   ex.: 0.7 ou 70 (padrao: 0.8)
train_frac = float(sys.argv[1]) if len(sys.argv) > 1 else 0.8
if train_frac > 1:
    train_frac /= 100
if not 0 < train_frac < 1:
    sys.exit("a fracao de treino deve estar entre 0 e 1 (ou entre 1 e 100, em %)")

df = pd.read_csv("data/train.csv")
#matriz = []
#for i in range(10):
#   matriz = df.iloc[i].drop("label").to_numpy().reshape(28, 28).astype(np.uint8)
#   img = Image.fromarray(matriz, mode='L')
#   img.save(f"images/imagem_{i}.png")


sample_train = df.groupby("label", group_keys=False).sample(frac=train_frac, random_state=69).sample(frac=1, random_state=69)
sample_test = df.drop(index=sample_train.index)
print(f"treino: {len(sample_train)} | teste: {len(sample_test)}")
sample_train.to_csv("data/train_sample.csv", index=False)
sample_test.to_csv("data/test_sample.csv", index=False)

n_outs = 10
eta = 1.5
err = 1e-2
max_epochs = 300

X = sample_train.iloc[:, 1:].to_numpy() / 255.0
X_test = sample_test.iloc[:, 1:].to_numpy() / 255.0

os.makedirs("inputs", exist_ok=True)

with open("inputs/in_train.txt", "w") as f:
    f.write(f"{sample_train.shape[1] - 1}\n")
    f.write(f"{n_outs}\n")
    f.write(f"{sample_train.shape[0]}\n")
    f.write(f"{eta}\n")
    f.write(f"{err}\n")
    f.write(f"{max_epochs}\n")

    np.savetxt(f, X, fmt="%.6f")

    labels = sample_train.iloc[:, 0].to_numpy()

    for v in labels:
        onehot = ["1" if i == v else "0" for i in range(10)]
        f.write(" ".join(onehot) + "\n")


with open("inputs/in_test.txt", "w") as f:
    f.write(f"{sample_test.shape[1] - 1}\n")
    f.write(f"{n_outs}\n")
    f.write(f"{sample_test.shape[0]}\n")
    f.write(f"{eta}\n")
    f.write(f"{err}\n")
    f.write(f"{max_epochs}\n")

    np.savetxt(f, X_test, fmt="%.6f")
    
    labels = sample_test.iloc[:, 0].to_numpy()
    for v in labels:
        onehot = ["1" if i == v else "0" for i in range(10)]
        f.write(" ".join(onehot) + "\n")






