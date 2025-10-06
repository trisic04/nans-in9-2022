import os
import numpy as np
import cv2
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
from PIL import Image
from IPython.display import display
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
import torch.nn.functional as F
from torchvision import datasets, transforms, models
from torch.optim.lr_scheduler import StepLR
from torchsummary import summary
from tqdm import tqdm
import torchvision.models as models
from torchvision.models import resnet50, ResNet50_Weights, vgg16, VGG16_Weights, efficientnet_b0, EfficientNet_B0_Weights, mobilenet_v2, MobileNet_V2_Weights
import glob
from random import shuffle
from sklearn.metrics import confusion_matrix
import seaborn as sns

torch.manual_seed(0)

# === PARAMETRI ===
data_path = r'C:\Users\Filip\Desktop\nansprojekat2\Dataset'
EPOCHS = [1, 1, 1, 1]  # Broj epoha za svaki model: ResNet50, VGG16, EfficientNet, MobileNet
BATCH_SIZE = 32

# === UČITAVANJE PODATAKA ===
class_name = os.listdir(data_path)
print(class_name)

def get_count(each_class):
    return len(os.listdir(data_path + '/' + each_class))

for each_class in class_name:
    print(f"Number of samples in {each_class} category {get_count(each_class)}")

class_map = {"Bus": 0, "Car": 1, "Truck": 2, "motorcycle": 3}
rev_class_map = {0: "Bus", 1: "Car", 2: "Truck", 3: "motorcycle"}

class CustomDataset(Dataset):
    def __init__(self, data, class_map, transform):
        self.data = data
        self.transform = transform
        self.class_map = class_map

    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        image_path, class_name = self.data[idx]
        img = Image.open(image_path).convert('RGB')
        class_id = self.class_map[class_name]
        class_id = torch.tensor(class_id)
        return self.transform(img), class_id

# Učitavanje slika
imgs_path = data_path + os.sep
file_list = glob.glob(imgs_path + "*")
data = []
for class_path in file_list:
    class_name = os.path.basename(class_path)
    for ext in ["*.jpg", "*.png", "*.JPG", "*.jpeg"]:
        for img_path in glob.glob(class_path + os.sep + ext):
            data.append([img_path, class_name])

shuffle(data)

train_len = int(0.7 * len(data))
train_set = data[0:train_len]
test_set = data[train_len:]

# Transformacije
train_transform = transforms.Compose([
    transforms.Resize(224),
    transforms.CenterCrop(224),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(degrees=20),
    transforms.GaussianBlur(5, sigma=0.60),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    transforms.RandomErasing()
])

test_transform = transforms.Compose([
    transforms.Resize(224),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

train_data = CustomDataset(train_set, class_map, train_transform)
test_data = CustomDataset(test_set, class_map, test_transform)
train_loader = DataLoader(train_data, batch_size=BATCH_SIZE, shuffle=True, pin_memory=True)
test_loader = DataLoader(test_data, batch_size=BATCH_SIZE, shuffle=False, pin_memory=True)

use_cuda = torch.cuda.is_available()
device = torch.device("cuda" if use_cuda else "cpu")
print(f"Available processor {device}")

# === FUNKCIJE ZA TRENIRANJE I TESTIRANJE ===
def train_model(model, device, train_loader, optimizer, criterion, train_losses, train_acc):
    model.train()
    pbar = tqdm(train_loader)
    correct = 0
    processed = 0
    for batch_idx, (data, target) in enumerate(pbar):
        data, target = data.to(device), target.to(device)
        optimizer.zero_grad()
        y_pred = model(data)
        loss = criterion(y_pred, target)
        train_losses.append(loss.item())
        loss.backward()
        optimizer.step()
        pred = y_pred.argmax(dim=1, keepdim=True)
        correct += pred.eq(target.view_as(pred)).sum().item()
        processed += len(data)
        pbar.set_description(desc=f'Loss={loss.item():.4f} Accuracy={100*correct/processed:.2f}%')
    train_acc.append(100 * correct / processed)

def test_model(model, device, test_loader, criterion, test_losses, test_acc, all_preds, all_targets):
    model.eval()
    test_loss = 0
    correct = 0
    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            test_loss += criterion(output, target).item()
            pred = output.argmax(dim=1, keepdim=True)
            correct += pred.eq(target.view_as(pred)).sum().item()
            all_preds.extend(pred.cpu().numpy().flatten())
            all_targets.extend(target.cpu().numpy())
    
    test_loss /= len(test_loader.dataset)
    test_losses.append(test_loss)
    accuracy = 100. * correct / len(test_loader.dataset)
    test_acc.append(accuracy)
    print(f'\nTest set: Average loss: {test_loss:.4f}, Accuracy: {correct}/{len(test_loader.dataset)} ({accuracy:.2f}%)\n')
    return accuracy

def set_parameter_requires_grad(model, feature_extracting=True):
    if feature_extracting:
        for param in model.parameters():
            param.requires_grad = False

# === FUNKCIJA ZA KREIRANJE MODELA ===
def create_model(model_name):
    if model_name == "ResNet50":
        model = models.resnet50(weights=ResNet50_Weights.DEFAULT)
        set_parameter_requires_grad(model)
        model.fc = nn.Sequential(
            nn.Linear(2048, 1024),
            nn.ReLU(),
            nn.Linear(1024, 512),
            nn.ReLU(),
            nn.Linear(512, len(class_map))
        )
    elif model_name == "VGG16":
        model = models.vgg16(weights=VGG16_Weights.DEFAULT)
        set_parameter_requires_grad(model)
        model.classifier[6] = nn.Sequential(
            nn.Linear(4096, 1024),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(1024, len(class_map))
        )
    elif model_name == "EfficientNet":
        model = models.efficientnet_b0(weights=EfficientNet_B0_Weights.DEFAULT)
        set_parameter_requires_grad(model)
        model.classifier[1] = nn.Sequential(
            nn.Linear(1280, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, len(class_map))
        )
    elif model_name == "MobileNet":
        model = models.mobilenet_v2(weights=MobileNet_V2_Weights.DEFAULT)
        set_parameter_requires_grad(model)
        model.classifier[1] = nn.Linear(1280, len(class_map))
    
    return model.to(device)

# === TRENIRANJE VIŠE MODELA ===
models_dict = {}
results = {}

model_names = ["ResNet50", "VGG16", "EfficientNet", "MobileNet"]

for idx, model_name in enumerate(model_names):
    print(f"\n{'='*50}")
    print(f"TRENIRANJE MODELA: {model_name} ({EPOCHS[idx]} epoha)")
    print(f"{'='*50}\n")
    
    model = create_model(model_name)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(filter(lambda p: p.requires_grad, model.parameters()), lr=0.01, momentum=0.9)
    
    train_losses = []
    test_losses = []
    train_acc = []
    test_acc = []
    all_preds = []
    all_targets = []
    
    num_epochs = EPOCHS[idx]  # Broj epoha za ovaj model
    
    for epoch in range(num_epochs):
        print(f"EPOCH: {epoch + 1}/{num_epochs}")
        train_model(model, device, train_loader, optimizer, criterion, train_losses, train_acc)
        test_model(model, device, test_loader, criterion, test_losses, test_acc, all_preds, all_targets)
    
    models_dict[model_name] = model
    results[model_name] = {
        'train_losses': train_losses,
        'test_losses': test_losses,
        'train_acc': train_acc,
        'test_acc': test_acc,
        'all_preds': all_preds,
        'all_targets': all_targets,
        'num_epochs': num_epochs  # Čuvamo broj epoha za svaki model
    }

# === VIZUALIZACIJA REZULTATA ===

# 1. Loss i Accuracy grafici za svaki model
for model_name in model_names:
    num_epochs = results[model_name]['num_epochs']
    
    fig, axs = plt.subplots(1, 2, figsize=(14, 5))
    
    # Loss - prilagođen za različit broj epoha
    train_losses = results[model_name]['train_losses']
    test_losses = results[model_name]['test_losses']
    
    axs[0].plot(train_losses, label='Train Loss', alpha=0.7)
    # Test loss se meri na kraju svake epohe
    test_x = np.linspace(0, len(train_losses), num_epochs, endpoint=False)
    axs[0].plot(test_x, test_losses, label='Test Loss', marker='o', linewidth=2)
    axs[0].set_title(f'{model_name} - Loss ({num_epochs} epochs)')
    axs[0].set_xlabel('Iteration')
    axs[0].set_ylabel('Loss')
    axs[0].legend()
    axs[0].grid(True)
    
    # Accuracy - prilagođen za različit broj epoha
    axs[1].plot(range(num_epochs), results[model_name]['train_acc'], label='Train Accuracy', alpha=0.7, marker='s')
    axs[1].plot(range(num_epochs), results[model_name]['test_acc'], label='Test Accuracy', marker='o', linewidth=2)
    axs[1].set_title(f'{model_name} - Accuracy ({num_epochs} epochs)')
    axs[1].set_xlabel('Epoch')
    axs[1].set_ylabel('Accuracy (%)')
    axs[1].legend()
    axs[1].grid(True)
    
    plt.tight_layout()
    plt.savefig(f'{model_name}_training_curves.png', dpi=150)
    plt.show()

# 2. Matrice konfuzije za svaki model
for model_name in model_names:
    cm = confusion_matrix(results[model_name]['all_targets'], results[model_name]['all_preds'])
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=rev_class_map.values(), 
                yticklabels=rev_class_map.values())
    plt.title(f'Confusion Matrix - {model_name}')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    plt.savefig(f'{model_name}_confusion_matrix.png', dpi=150)
    plt.show()

# 3. Poređenje svih modela - prilagođeno za različit broj epoha
plt.figure(figsize=(12, 6))
for model_name in model_names:
    num_epochs = results[model_name]['num_epochs']
    plt.plot(range(num_epochs), results[model_name]['test_acc'], label=f'{model_name} ({num_epochs} epochs)', marker='o')
plt.title('Test Accuracy Comparison - All Models')
plt.xlabel('Epoch')
plt.ylabel('Accuracy (%)')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig('all_models_comparison.png', dpi=150)
plt.show()

# 4. Finalni rezultati
print("\n" + "="*60)
print("FINALNI REZULTATI:")
print("="*60)
for model_name in model_names:
    final_acc = results[model_name]['test_acc'][-1]
    num_epochs = results[model_name]['num_epochs']
    print(f"{model_name:15s} - Final Test Accuracy: {final_acc:.2f}% ({num_epochs} epochs)")
print("="*60)