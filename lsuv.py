import math
import torch
import torch.nn as nn

@torch.no_grad()
def he_init_mlp(model: nn.Module):
    for layer in [model.fc1, model.fc2, model.fc3]:
        if isinstance(layer, nn.Linear):
            nn.init.kaiming_normal_(layer.weight, nonlinearity="relu")
            if layer.bias is not None:
                nn.init.zeros_(layer.bias)

@torch.no_grad()
def orthogonal_init_linear(linear: nn.Linear):
    # Poids orthogonaux (comme pré-init ortho de LSUV)
    nn.init.orthogonal_(linear.weight)
    if linear.bias is not None:
        nn.init.zeros_(linear.bias)

@torch.no_grad()
def lsuv_init_mlp(model: nn.Module, sample_batch: torch.Tensor, tol=0.1, max_iter=10):
    """
    LSUV simplifié pour notre MLP:
    - orthogonal init sur fc1, fc2, fc3
    - puis on ajuste fc1 puis fc2 (fc3 on peut aussi, mais souvent inutile pour la démo)
    On veut Var(sortie de couche) ~ 1.
    """
    device = sample_batch.device
    model.eval()

    # 1) Ortho init
    for layer in [model.fc1, model.fc2, model.fc3]:
        orthogonal_init_linear(layer)

    # helper: mesurer la variance de sortie d'une couche (avec hook)
    def measure_layer_var(layer: nn.Module):
        out_holder = {}

        def hook(module, inp, out):
            out_holder["out"] = out.detach()

        h = layer.register_forward_hook(hook)
        _ = model(sample_batch)
        h.remove()
        out = out_holder["out"]
        return out.var(unbiased=False).item()

    # 2) Ajustement couche par couche (fc1 puis fc2)
    for layer in [model.fc1, model.fc2]:
        for i in range(max_iter):
            var = measure_layer_var(layer)
            if abs(var - 1.0) < tol:
                break
            scale = 1.0 / math.sqrt(var + 1e-8)
            layer.weight.mul_(scale)
        # print de debug (utile pour ta démo)
        final_var = measure_layer_var(layer)
        print(f"LSUV {layer.__class__.__name__}: final var={final_var:.4f} (iters <= {max_iter})")
