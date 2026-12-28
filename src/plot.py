import numpy as np
import matplotlib.pyplot as plt
import sys

# uso: python3 plot_predict.py [caminho_do_arquivo]
path = "predict_sweep.txt"
err = float(sys.argv[1])

data = np.loadtxt(path)
x = data[:, 0]
y_pred = data[:, 1]
y_true = np.sin(x)
plt.figure(figsize=(8, 5))
plt.plot(x, y_true, label="sin(x) real", linewidth=2)
plt.plot(x, y_pred, label="predição da rede", linestyle="--", linewidth=2)
plt.figtext(0.1, 0.75, f"\n Erro: {err}", fontsize=11)
plt.xlabel("x")
plt.ylabel("y")
plt.title("Predição da rede vs sin(x)")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("predict_plot.png", dpi=150)
print("Gráfico salvo em predict_plot.png")
