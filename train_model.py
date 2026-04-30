import torch
import torch.nn as nn
import torch.optim as optim
from torchvision.models import resnet18, ResNet18_Weights
from tqdm import tqdm
import matplotlib.pyplot as plt
import pandas as pd
import os
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

# ====================== DATA LOADING ======================
df = pd.read_csv('uicrit_public.csv')
df_avg = df.groupby('rico_id')['usability_rating'].mean().reset_index()
df_avg = df_avg.rename(columns={'usability_rating': 'score'})

rico_screenshot_dir = 'unique_uis/combined'   # Change only if needed

class UIDataset(Dataset):
    def __init__(self, df, img_dir, transform=None):
        self.df = df
        self.img_dir = img_dir
        self.transform = transform
        
        valid_rows = []
        for idx, row in df.iterrows():
            img_path = os.path.join(self.img_dir, f"{int(row['rico_id'])}.jpg")
            if os.path.exists(img_path):
                valid_rows.append(row)
        
        self.df = pd.DataFrame(valid_rows).reset_index(drop=True)
        print(f"✅ Found {len(self.df)} valid images out of {len(df)}")

    def __len__(self):
        return len(self.df)
    
    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_path = os.path.join(self.img_dir, f"{int(row['rico_id'])}.jpg")
        image = Image.open(img_path).convert('RGB')
        score = torch.tensor([row['score'] / 10.0], dtype=torch.float32)
        
        if self.transform:
            image = self.transform(image)
        return image, score

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

dataset = UIDataset(df_avg, rico_screenshot_dir, transform=transform)

train_size = int(0.8 * len(dataset))
val_size = int(0.1 * len(dataset))
test_size = len(dataset) - train_size - val_size
train_ds, val_ds, test_ds = torch.utils.data.random_split(dataset, [train_size, val_size, test_size])

train_loader = DataLoader(train_ds, batch_size=32, shuffle=True, num_workers=0)
val_loader = DataLoader(val_ds, batch_size=32, shuffle=False, num_workers=0)

print(f"✅ Data loaded! {len(train_ds)} training images, {len(val_ds)} validation")

# ====================== MODEL TRAINING ======================
model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
model.fc = nn.Linear(model.fc.in_features, 1)

device = torch.device('cpu')
model = model.to(device)

criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)


for param in model.parameters():
    param.requires_grad = False
for param in model.fc.parameters():
    param.requires_grad = True

num_epochs = 10
train_losses, val_losses = [], []

for epoch in range(num_epochs):
    model.train()
    train_loss = 0
    for images, scores in tqdm(train_loader):
        images, scores = images.to(device), scores.to(device)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, scores)
        loss.backward()
        optimizer.step()
        train_loss += loss.item()
    
    # Validation
    model.eval()
    val_loss = 0
    with torch.no_grad():
        for images, scores in val_loader:
            images, scores = images.to(device), scores.to(device)
            outputs = model(images)
            val_loss += criterion(outputs, scores).item()
    
    train_losses.append(train_loss / len(train_loader))
    val_losses.append(val_loss / len(val_loader))
    print(f"Epoch {epoch+1}/{num_epochs} → Train Loss: {train_losses[-1]:.4f} | Val Loss: {val_losses[-1]:.4f}")

torch.save(model.state_dict(), 'ui_usability_model.pth')
print("✅ Model saved successfully!")

plt.plot(train_losses, label='Train Loss')
plt.plot(val_losses, label='Val Loss')
plt.legend()
plt.title('Training Progress')
plt.savefig('loss_plot.png')
print("✅ Loss plot saved!")