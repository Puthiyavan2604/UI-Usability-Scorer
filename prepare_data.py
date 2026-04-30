import pandas as pd
import os
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

# Load ratings
df = pd.read_csv('uicrit_public.csv')

# Average scores per UI
df_avg = df.groupby('rico_id')['usability_rating'].mean().reset_index()
df_avg = df_avg.rename(columns={'usability_rating': 'score'})

# ================== IMPORTANT: CHANGE PATH IF NEEDED ==================
rico_screenshot_dir = 'unique_uis/combined'   # Most common path

class UIDataset(Dataset):
    def __init__(self, df, img_dir, transform=None):
        self.df = df
        self.img_dir = img_dir
        self.transform = transform
        
        # Filter only images that actually exist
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

# Image preprocessing
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

dataset = UIDataset(df_avg, rico_screenshot_dir, transform=transform)

# Split dataset
train_size = int(0.8 * len(dataset))
val_size = int(0.1 * len(dataset))
test_size = len(dataset) - train_size - val_size

train_ds, val_ds, test_ds = torch.utils.data.random_split(dataset, [train_size, val_size, test_size])

train_loader = DataLoader(train_ds, batch_size=32, shuffle=True, num_workers=0)
val_loader = DataLoader(val_ds, batch_size=32, shuffle=False, num_workers=0)

print(f"✅ Dataset ready! {len(train_ds)} training images, {len(val_ds)} validation")