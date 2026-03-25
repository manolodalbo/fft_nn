import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from src.config_loader import cfg


def compute_mean_std(dataset):
    """
    Computes the mean and standard deviation of a dataset.
    We use a temporary loader to iterate through the data once.
    """
    loader = DataLoader(
        dataset, batch_size=1024, shuffle=False, num_workers=cfg.data.num_workers
    )

    cnt = 0  # this is the count of processed...
    fst_moment = 0.0  # this is the mean
    snd_moment = 0.0  # this is the mean of squares

    for images, _ in loader:
        b, c, h, w = images.shape
        nb_pixels = b * h * w
        sum_ = torch.sum(images, dim=[0, 2, 3])
        sum_of_square = torch.sum(images**2, dim=[0, 2, 3])

        fst_moment = (cnt * fst_moment + sum_) / (cnt + nb_pixels)
        snd_moment = (cnt * snd_moment + sum_of_square) / (cnt + nb_pixels)
        cnt += nb_pixels

    mean = fst_moment
    std = torch.sqrt(snd_moment - fst_moment**2)
    return mean, std


def get_loaders():
    """
    Computes MNIST statistics on the fly and returns normalized DataLoaders.
    """
    raw_train_dataset = datasets.MNIST(
        root="./data", train=True, download=True, transform=transforms.ToTensor()
    )

    mean, std = compute_mean_std(raw_train_dataset)
    print(f"Calculated Mean: {mean.item():.4f}, Std: {std.item():.4f}")

    transform = transforms.Compose(
        [transforms.ToTensor(), transforms.Normalize(mean.tolist(), std.tolist())]
    )

    train_dataset = datasets.MNIST(
        root="./data", train=True, download=True, transform=transform
    )
    test_dataset = datasets.MNIST(
        root="./data", train=False, download=True, transform=transform
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=cfg.data.batch_size,
        shuffle=True,
        num_workers=cfg.data.num_workers,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=cfg.data.batch_size,
        shuffle=False,
        num_workers=cfg.data.num_workers,
    )

    return train_loader, test_loader
