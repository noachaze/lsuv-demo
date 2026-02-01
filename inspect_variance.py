import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

from model import MLP

def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Device:", device)

    # 1) Data: un seul batch suffit
    transform = transforms.Compose([transforms.ToTensor()])
    test_ds = datasets.MNIST(root="./data", train=False, download=True, transform=transform)
    loader = DataLoader(test_ds, batch_size=256, shuffle=False)

    x, y = next(iter(loader))
    x = x.to(device)

    # 2) Model
    model = MLP(hidden_dim=256).to(device)
    model.eval()

    # 3) Hook pour capturer les sorties de couches
    activations = {}

    def save_activation(name):
        def hook(module, inp, out):
            activations[name] = out.detach()
        return hook

    h1 = model.fc1.register_forward_hook(save_activation("fc1_out"))
    h2 = model.fc2.register_forward_hook(save_activation("fc2_out"))

    # 4) Forward
    with torch.no_grad():
        _ = model(x)

    # 5) Mesure variance
    for k in ["fc1_out", "fc2_out"]:
        a = activations[k]
        var = a.var(unbiased=False).item()
        mean = a.mean().item()
        print(f"{k}: mean={mean:.4f} var={var:.4f}")

    # 6) clean hooks
    h1.remove()
    h2.remove()

if __name__ == "__main__":
    main()
