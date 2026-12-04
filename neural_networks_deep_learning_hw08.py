import random
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import transforms
from torchvision.datasets import ImageFolder
import json
import torch

# Reproducibility
SEED = 42

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

torch.use_deterministic_algorithms(True)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

device = torch.device("cpu")

evaluation_transform = transforms.Compose([
    transforms.Resize(
        (200, 200),
        interpolation=transforms.InterpolationMode.BILINEAR
    ),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# Create the HairModel
class HairModel(nn.Module):

    def __init__(self):
        super().__init__()

        self.conv = nn.Conv2d(
            3, 32,
            kernel_size=3,
            stride=1,
            padding=0
        )

        self.pool = nn.MaxPool2d(kernel_size=2)

        self.hidden = nn.Linear(
            32 * 99 * 99,
            64
        )

        self.output = nn.Linear(64, 1)

    # Q2: number o parameters
    # Conv2D (3, 32, kernel_size=3
    # (3 x 3 x 3 x 32) + 32 = 896

    # hidden layer
    # nn.Linear(32 * 99 * 99, 64)
    # (32 x 99 x 99 x 64) + 65 = 20070464

    # output layer
    # nn.Linear(64, 1)
    # (64 x 1) + 1 = 65

    # SUM = 896 + 20070464 + 65 = 20071425


    def forward(self, x):

        x = self.pool(nn.functional.relu(self.conv(x)))

        x = x.flatten(start_dim=1)

        x = nn.functional.relu(self.hidden(x))

        return self.output(x)

# Understanding the architecture:
# 1. Convolution: extracts image features.
# 2. ReLU: introduces non-linearity.
# 3. MaxPool: reduces image dimensions.
# 4. Flatten: converts features into a vector.
# 5. Hidden layer: contains 64 neurons.
# 6. Output layer: produces one logit.

# Initialize the model, loss, and optimizer
model = HairModel().to(device)

criterion = nn.BCEWithLogitsLoss()

optimizer = torch.optim.SGD(
    model.parameters(),
    lr=0.002,
    momentum=0.8
)

# Create DataSets


# Define transformations
train_transform = evaluation_transform

evaluation_transform = transforms.Compose([
    transforms.Resize(
        (200, 200),
        interpolation=transforms.InterpolationMode.BILINEAR
    ),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# Load datasets
train_dataset = ImageFolder(
    root="data/train",
    transform=train_transform
)

evaluation_dataset = ImageFolder(
    root="data/test",
    transform=evaluation_transform
)

print("Training images:", len(train_dataset))
print("Evaluation images:", len(evaluation_dataset))
print("Classes:", train_dataset.classes)

# Create DataLoaders

loader_generator = torch.Generator().manual_seed(SEED)

train_loader = DataLoader(
    train_dataset,
    batch_size=20,
    shuffle=True,
    num_workers=0,
    generator=loader_generator
)

evaluation_loader = DataLoader(
    evaluation_dataset,
    batch_size=20,
    shuffle=False,
    num_workers=0
)



num_epochs = 0

history = {
    "train_loss": [],
    "train_accuracy": [],
    "evaluation_loss": [],
    "evaluation_accuracy": []
}

for epoch in range(num_epochs):

    # TRAINING
    model.train()

    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in train_loader:

        images = images.to(device)
        labels = labels.float().to(device)
        labels = labels.view(-1, 1)

        optimizer.zero_grad()

        outputs = model(images)

        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        batch_size = labels.size(0)

        running_loss += loss.item() * batch_size

        probabilities = torch.sigmoid(outputs)
        predictions = (probabilities >= 0.5).float()

        correct += (predictions == labels).sum().item()
        total += batch_size

    train_loss = running_loss / total
    train_accuracy = correct / total

    # EVALUATION
    model.eval()

    evaluation_loss = 0.0
    evaluation_correct = 0
    evaluation_total = 0

    with torch.no_grad():

        for images, labels in evaluation_loader:

            images = images.to(device)
            labels = labels.float().to(device)
            labels = labels.view(-1, 1)

            outputs = model(images)

            loss = criterion(outputs, labels)

            batch_size = labels.size(0)

            evaluation_loss += loss.item() * batch_size

            probabilities = torch.sigmoid(outputs)
            predictions = (probabilities >= 0.5).float()

            evaluation_correct += (predictions == labels).sum().item()
            evaluation_total += batch_size

    evaluation_loss = evaluation_loss / evaluation_total
    evaluation_accuracy = evaluation_correct / evaluation_total

    # STORE METRICS
    history["train_loss"].append(train_loss)
    history["train_accuracy"].append(train_accuracy)
    history["evaluation_loss"].append(evaluation_loss)
    history["evaluation_accuracy"].append(evaluation_accuracy)

    print(f"Epoch [{epoch+1}/{num_epochs}]")
    print(f"Train Loss: {train_loss:.4f}")
    print(f"Train Accuracy: {train_accuracy:.4f}")
    print(f"Evaluation Loss: {evaluation_loss:.4f}")
    print(f"Evaluation Accuracy: {evaluation_accuracy:.4f}")
    print("--------------------------------")

# SAVE JSON FILE
if num_epochs != 0:
    with open("history_baseline.json", "w") as f:
        json.dump(history, f, indent=4)
    print("history_baseline.json saved successfully!")


with open("history_baseline.json", "r") as file:
    data = json.load(file)
print(data.keys())
print("Number of epochs:", len(data["train_loss"]))

# Q3
median_accuracy = np.median(data["train_accuracy"])

print("Median train accuracy:", round(median_accuracy, 2))

# Q4 Population standard deviation

values = data["train_loss"]

std_loss = np.std(values, ddof=0)

print("Population standard deviation:", round(std_loss, 3))



# train the model
num_epochs = 0

for epoch in range(num_epochs):

    model.train()

    running_loss = 0.0

    for images, labels in train_loader:

        images = images.to(device)
        labels = labels.float().to(device)

        labels = labels.view(-1, 1)

        optimizer.zero_grad()

        outputs = model(images)

        loss = criterion(outputs, labels)

        loss.backward()

        optimizer.step()

        running_loss += loss.item()

    epoch_loss = running_loss / len(train_loader)

    print(
        f"Epoch [{epoch+1}/{num_epochs}], "
        f"Loss: {epoch_loss:.4f}"
    )

# Evaluate the model

model.eval()

correct = 0
total = 0

with torch.no_grad():

    for images, labels in evaluation_loader:

        images = images.to(device)
        labels = labels.float().to(device)

        labels = labels.view(-1, 1)

        outputs = model(images)

        probabilities = torch.sigmoid(outputs)

        predictions = (probabilities >= 0.5).float()

        correct += (predictions == labels).sum().item()

        total += labels.numel()

accuracy = 100 * correct / total

print(f"Evaluation Accuracy: {accuracy:.2f}%")

# Q2 total number of parameters

for name, param in model.named_parameters():
    print(name, param.numel())

print(
    "Total:",
    sum(p.numel() for p in model.parameters())
)

