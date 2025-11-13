import torch, gpytorch

def train_one(model, likelihood, train_x, train_y, lr=0.01, max_epochs=450, es_patience=90, num_epochs=None):
    """MLL ile eğitim + erken durdurma."""
    model.train(); likelihood.train()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    mll = gpytorch.mlls.ExactMarginalLogLikelihood(likelihood, model)
    best = float("inf"); noimp = 0
    # Use num_epochs if provided, otherwise use max_epochs
    epochs = num_epochs if num_epochs is not None else max_epochs
    with gpytorch.settings.cholesky_jitter(1e-3):
        for _ in range(epochs):
            opt.zero_grad()
            out = model(train_x)
            loss = -mll(out, train_y)
            loss.backward(); opt.step()
            cur = loss.item()
            if cur < best - 1e-6:
                best, noimp = cur, 0
            else:
                noimp += 1
                if noimp >= es_patience:
                    break
    return best
