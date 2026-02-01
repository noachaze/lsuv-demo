import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from tqdm import tqdm

from model import MLP
from lsuv import lsuv_init_mlp


def accuracy(logits, y):
    return (logits.argmax(dim=1) == y).float().mean().item()


def get_loaders():
    transform = transforms.Compose([transforms.ToTensor()])
    train_ds = datasets.MNIST(root="./data", train=True, download=True, transform=transform)
    test_ds = datasets.MNIST(root="./data", train=False, download=True, transform=transform)

    train_loader = DataLoader(train_ds, batch_size=128, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=256, shuffle=False)
    return train_loader, test_loader


@torch.no_grad()
def eval_model(model, test_loader, device):
    model.eval()
    acc = 0.0
    for x, y in test_loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        acc += accuracy(logits, y)
    return acc / len(test_loader)


def train_one_epoch(model, train_loader, optimizer, criterion, device):
    model.train()
    pbar = tqdm(train_loader, leave=False)
    for x, y in pbar:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        logits = model(x)
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()
        pbar.set_postfix(loss=f"{loss.item():.3f}")


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Device:", device)

    train_loader, test_loader = get_loaders()

    # Pour LSUV, on a besoin d'un batch exemple
    x0, _ = next(iter(test_loader))
    x0 = x0.to(device)

    def run_experiment(name, init_lsuv=False):
        model = MLP(hidden_dim=256).to(device)
        if init_lsuv:
            print(f"\n== {name}: applying LSUV init ==")
            lsuv_init_mlp(model, x0, tol=0.1, max_iter=10)
        else:
            print(f"\n== {name}: default init ==")

        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9)

        for epoch in range(1, 4):
            train_one_epoch(model, train_loader, optimizer, criterion, device)
            test_acc = eval_model(model, test_loader, device)
            print(f"{name} | epoch {epoch}: test_acc={test_acc:.4f}")

    run_experiment("Baseline", init_lsuv=False)
    run_experiment("LSUV", init_lsuv=True)


if __name__ == "__main__":
    main()
