import os
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, random_split
import matplotlib.pyplot as plt

# ==========================
# 1. DATASET PATH
# ==========================
train_dir = "Dataset_1"   

# Check if dataset path exists
if not os.path.exists(train_dir):
    raise FileNotFoundError(f"Dataset path {train_dir} not found!")

print("Using dataset path:", train_dir)
print("Subfolders (classes):", os.listdir(train_dir))

# ==========================
# 2. TRANSFORMATIONS
# ==========================
transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(15),
    transforms.ToTensor()
])

# ==========================
# 3. LOAD DATA & SPLIT
# ==========================
full_dataset = datasets.ImageFolder(train_dir, transform=transform)

train_size = int(0.8 * len(full_dataset))
test_size = len(full_dataset) - train_size
train_dataset, test_dataset = random_split(full_dataset, [train_size, test_size])

train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)

print("Classes:", full_dataset.classes)
print("Train samples:", len(train_dataset))
print("Test samples:", len(test_dataset))

# ==========================
# 4. DEFINE CNN MODEL
# ==========================
class CNN(nn.Module):
    def __init__(self):
        super(CNN, self).__init__()
        self.conv1 = nn.Conv2d(3, 32, kernel_size=3)
        self.pool = nn.MaxPool2d(2, 2)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3)
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3)
        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear(128 * 26 * 26, 128)
        self.dropout = nn.Dropout(0.5)
        self.fc2 = nn.Linear(128, 1)  # binary output (fresh/spoiled)

    def forward(self, x):
        x = torch.relu(self.conv1(x))
        x = self.pool(x)
        x = torch.relu(self.conv2(x))
        x = self.pool(x)
        x = torch.relu(self.conv3(x))
        x = self.pool(x)
        x = self.flatten(x)
        x = torch.relu(self.fc1(x))
        x = self.dropout(x)
        x = torch.sigmoid(self.fc2(x))
        return x

model = CNN()

# ==========================
# 5. TRAINING SETUP
# ==========================
criterion = nn.BCELoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

train_acc, val_acc = [], []
train_loss, val_loss = [], []

# ==========================
# 6. TRAINING LOOP
# ==========================
for epoch in range(10):
    model.train()
    running_loss, correct, total = 0.0, 0, 0
    for inputs, labels in train_loader:
        labels = labels.unsqueeze(1).float()
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()
        predicted = (outputs >= 0.5).int()
        correct += (predicted == labels.int()).sum().item()
        total += labels.size(0)

    acc = 100 * correct / total
    train_acc.append(acc)
    train_loss.append(running_loss/len(train_loader))

    # Validation
    model.eval()
    v_loss, v_correct, v_total = 0.0, 0, 0
    with torch.no_grad():
        for inputs, labels in test_loader:
            labels = labels.unsqueeze(1).float()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            v_loss += loss.item()
            predicted = (outputs >= 0.5).int()
            v_correct += (predicted == labels.int()).sum().item()
            v_total += labels.size(0)

    val_acc.append(100 * v_correct / v_total)
    val_loss.append(v_loss/len(test_loader))

    print(f"Epoch {epoch+1}/10 | Train Acc: {acc:.2f}% | Val Acc: {val_acc[-1]:.2f}%")

# ==========================
# 7. PLOT GRAPHS
# ==========================
plt.figure(figsize=(12,4))
plt.subplot(1,2,1)
plt.plot(train_acc, label="Train Acc")
plt.plot(val_acc, label="Val Acc")
plt.title("Accuracy")
plt.legend()

plt.subplot(1,2,2)
plt.plot(train_loss, label="Train Loss")
plt.plot(val_loss, label="Val Loss")
plt.title("Loss")
plt.legend()
plt.show()
