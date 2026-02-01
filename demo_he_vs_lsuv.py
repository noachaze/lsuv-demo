import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

from model import MLP
from lsuv import lsuv_init_mlp, he_init_mlp

def get_batch(device, batch_size=256):
    transform = transforms.Compose([transforms.ToTensor()])
    ds = datasets.MNIST(root="./data", train=False, download=True, transform=transform)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False)
    x, y = next(iter(loader))
    return x.to(device), y.to(device)

@torch.no_grad()
def measure_vars(model, x):
    vars_out = {}

    def hook(name):
        def _h(m, inp, out):
            vars_out[name] = out.detach().var(unbiased=False).item()
        return _h

    h1 = model.fc1.register_forward_hook(hook("fc1"))
    h2 = model.fc2.register_forward_hook(hook("fc2"))
    _ = model(x)
    h1.remove(); h2.remove()
    return vars_out

def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Device:", device)
    x, _ = get_batch(device)

    # --- He init ---
    model_he = MLP(hidden_dim=256).to(device).eval()
    he_init_mlp(model_he)
    v_he = measure_vars(model_he, x)
    print("He init variances:", v_he)

    # --- LSUV init ---
    model_lsuv = MLP(hidden_dim=256).to(device).eval()
    lsuv_init_mlp(model_lsuv, x, tol=0.1, max_iter=10)
    v_lsuv = measure_vars(model_lsuv, x)
    print("LSUV variances:", v_lsuv)

if __name__ == "__main__":
    main()
