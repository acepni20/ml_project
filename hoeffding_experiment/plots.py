import matplotlib.pyplot as plt
from .funcs import rosenbrock_2d

def plot_mean_with_true_contours(test_x, mu_test, train_x, val_x, title_suffix=""):
    tx = test_x.detach().cpu().numpy()
    x, y = tx[:, 0], tx[:, 1]
    true_test = rosenbrock_2d(test_x).detach().cpu().numpy()

    fig, ax = plt.subplots(figsize=(7.5, 6.0))
    cf = ax.tricontourf(x, y, mu_test, levels=30, cmap="viridis")
    ax.tricontour(x, y, true_test, levels=12, colors="k", linewidths=0.7, linestyles="--")
    tr = train_x.detach().cpu().numpy()
    va = val_x.detach().cpu().numpy()
    ax.scatter(tr[:, 0], tr[:, 1], c="crimson", s=16, label="Train", alpha=0.75)
    ax.scatter(va[:, 0], va[:, 1], c="royalblue", s=16, label="Val", alpha=0.75, marker="s")
    ax.set_title(f"GP Tahmin (Mean) + Gerçek Konturlar{title_suffix}")
    ax.set_xlabel("x"); ax.set_ylabel("y"); ax.legend(loc="upper right")
    fig.colorbar(cf, ax=ax, label="Tahmin (Mean)")
    plt.tight_layout(); plt.show()
