!pip install -q torch torchvision transformers matplotlib seaborn tqdm

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
import torchvision
import torchvision.transforms as transforms
from transformers import DistilBertModel, DistilBertConfig, DistilBertTokenizer
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from tqdm import tqdm
import os

# ==========================================
# 1. CONFIGURATION & DEVICE SETUP
# ==========================================
class Config:
    debug = False
    batch_size = 64
    num_workers = 2
    head_lr = 1e-3
    image_encoder_lr = 1e-4
    text_encoder_lr = 1e-5
    weight_decay = 1e-3
    patience = 2
    factor = 0.8
    epochs = 4  # Kept low for demonstration speed
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_name = 'distilbert-base-uncased'
    image_embedding = 2048
    text_embedding = 768
    projection_dim = 256
    max_length = 32
    pretrained = True # Use pretrained weights for faster convergence in demo
    temperature = 1.0
    image_size = 128 # Resize CIFAR images slightly larger

print(f"Using device: {Config.device}")

# ==========================================
# 2. DATASET STRATEGY (CIFAR-10 PROXY)
# ==========================================
# We use CIFAR-10 images and generate natural language captions for them.
# This simulates the (Image, Text) pairing found in the CLIP paper.

class CIFAR10CaptionDataset(Dataset):
    def __init__(self, train=True, transform=None, tokenizer=None):
        self.dataset = torchvision.datasets.CIFAR10(
            root='./data', train=train, download=True, transform=None
        )
        self.transform = transform
        self.tokenizer = tokenizer
        self.classes = self.dataset.classes
        # Template prompts to simulate natural language
        self.templates = [
            "a photo of a {}",
            "an image showing a {}",
            "this is a {}",
            "a picture of the {}"
        ]

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        image, label_idx = self.dataset[idx]
        label_text = self.classes[label_idx]
        
        # Randomly select a template to enforce invariance to phrasing
        template = np.random.choice(self.templates)
        caption = template.format(label_text)

        if self.transform:
            image = self.transform(image)

        # Tokenize text
        encoded_query = self.tokenizer(
            caption,
            padding='max_length',
            truncation=True,
            max_length=Config.max_length,
            return_tensors='pt'
        )
        
        item = {
            'image': image,
            'input_ids': encoded_query['input_ids'][0],
            'attention_mask': encoded_query['attention_mask'][0],
            'label_text': label_text # For visualization later
        }
        return item

# Transforms
transform = transforms.Compose([
    transforms.Resize((Config.image_size, Config.image_size)),
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
])

tokenizer = DistilBertTokenizer.from_pretrained(Config.model_name)

train_ds = CIFAR10CaptionDataset(train=True, transform=transform, tokenizer=tokenizer)
train_loader = DataLoader(train_ds, batch_size=Config.batch_size, shuffle=True, num_workers=Config.num_workers)

# ==========================================
# 3. MODEL ARCHITECTURE
# ==========================================

class ProjectionHead(nn.Module):
    def __init__(self, embedding_dim, projection_dim, dropout=0.1):
        super().__init__()
        self.projection = nn.Linear(embedding_dim, projection_dim)
        self.gelu = nn.GELU()
        self.fc = nn.Linear(projection_dim, projection_dim)
        self.dropout = nn.Dropout(dropout)
        self.layer_norm = nn.LayerNorm(projection_dim)
    
    def forward(self, x):
        projected = self.projection(x)
        x = self.gelu(projected)
        x = self.fc(x)
        x = self.dropout(x)
        x = x + projected
        x = self.layer_norm(x)
        return x

class ImageEncoder(nn.Module):
    def __init__(self, pretrained=Config.pretrained):
        super().__init__()
        # Using ResNet50 for image feature extraction
        self.model = torchvision.models.resnet50(weights='DEFAULT' if pretrained else None)
        # Replace the classifier head with Identity to get raw features (2048 dims)
        self.model.fc = nn.Identity()
        
        # Freeze early layers to speed up training in Colab
        for param in self.model.parameters():
            param.requires_grad = True # Fine-tune all for best results, or set False to freeze

    def forward(self, x):
        return self.model(x)

class TextEncoder(nn.Module):
    def __init__(self, model_name=Config.model_name, pretrained=Config.pretrained):
        super().__init__()
        if pretrained:
            self.model = DistilBertModel.from_pretrained(model_name)
        else:
            config = DistilBertConfig()
            self.model = DistilBertModel(config)
        
        # Make text encoder trainable (fine-tuning)
        for p in self.model.parameters():
            p.requires_grad = True

    def forward(self, input_ids, attention_mask):
        output = self.model(input_ids=input_ids, attention_mask=attention_mask)
        last_hidden_state = output.last_hidden_state
        # CLIP uses the representation of the EOS token, or pooled CLS. 
        # DistilBERT CLS is at index 0.
        return last_hidden_state[:, 0, :]

class CLIPModel(nn.Module):
    def __init__(self, 
                 image_embedding=Config.image_embedding, 
                 text_embedding=Config.text_embedding,
                 projection_dim=Config.projection_dim):
        super().__init__()
        self.image_encoder = ImageEncoder()
        self.text_encoder = TextEncoder()
        
        self.image_projection = ProjectionHead(embedding_dim=image_embedding, projection_dim=projection_dim)
        self.text_projection = ProjectionHead(embedding_dim=text_embedding, projection_dim=projection_dim)
        
        # Learnable temperature parameter
        self.logit_scale = nn.Parameter(torch.ones([]) * np.log(1 / 0.07))

    def forward(self, image, input_ids, attention_mask):
        # 1. Encode Image and Text
        image_features = self.image_encoder(image)
        text_features = self.text_encoder(input_ids, attention_mask)
        
        # 2. Project to shared embedding space
        image_embeddings = self.image_projection(image_features)
        text_embeddings = self.text_projection(text_features)

        # 3. Normalize embeddings (crucial for dot product similarity)
        image_embeddings = F.normalize(image_embeddings, p=2, dim=-1)
        text_embeddings = F.normalize(text_embeddings, p=2, dim=-1)

        return image_embeddings, text_embeddings

# ==========================================
# 4. TRAINING LOGIC
# ==========================================

def contrastive_loss(image_embeddings, text_embeddings, logit_scale):
    # Calculate similarity matrix (logits)
    # (Batch_Size, Proj_Dim) @ (Proj_Dim, Batch_Size) -> (Batch_Size, Batch_Size)
    logits = (text_embeddings @ image_embeddings.T) * logit_scale.exp()
    
    # Targets are simply the diagonal (0, 1, 2, ...)
    # Image i should match Text i
    labels = torch.arange(logits.size(0)).to(Config.device)
    
    # Symmetric Loss: Loss(Text->Image) + Loss(Image->Text)
    loss_i = F.cross_entropy(logits, labels)
    loss_t = F.cross_entropy(logits.T, labels)
    
    return (loss_i + loss_t) / 2

model = CLIPModel().to(Config.device)
optimizer = optim.AdamW([
    {'params': model.image_encoder.parameters(), 'lr': Config.image_encoder_lr},
    {'params': model.text_encoder.parameters(), 'lr': Config.text_encoder_lr},
    {'params': model.image_projection.parameters(), 'lr': Config.head_lr},
    {'params': model.text_projection.parameters(), 'lr': Config.head_lr}
], weight_decay=Config.weight_decay)

lr_scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer, mode='min', patience=Config.patience, factor=Config.factor
)

# Training Loop
loss_history = []

print("Starting Training...")
for epoch in range(Config.epochs):
    model.train()
    train_loss = 0.0
    pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{Config.epochs}")
    
    for batch in pbar:
        images = batch['image'].to(Config.device)
        input_ids = batch['input_ids'].to(Config.device)
        attention_mask = batch['attention_mask'].to(Config.device)

        optimizer.zero_grad()
        
        image_embeds, text_embeds = model(images, input_ids, attention_mask)
        
        loss = contrastive_loss(image_embeds, text_embeds, model.logit_scale)
        
        loss.backward()
        optimizer.step()
        
        train_loss += loss.item()
        pbar.set_postfix({'loss': loss.item()})
    
    avg_loss = train_loss / len(train_loader)
    loss_history.append(avg_loss)
    lr_scheduler.step(avg_loss)
    print(f"Epoch {epoch+1} Complete. Avg Loss: {avg_loss:.4f}")

# ==========================================
# 5. VISUALIZATION HELPERS
# ==========================================

def plot_training_loss(loss_history):
    plt.figure(figsize=(10, 5))
    plt.plot(loss_history, marker='o', label='Training Loss')
    plt.title('Contrastive Loss over Epochs')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.grid(True)
    plt.legend()
    plt.show()

def visualize_similarity_matrix(model, dataloader):
    model.eval()
    # Get a single batch
    batch = next(iter(dataloader))
    images = batch['image'].to(Config.device)
    input_ids = batch['input_ids'].to(Config.device)
    attention_mask = batch['attention_mask'].to(Config.device)
    
    with torch.no_grad():
        img_emb, txt_emb = model(images, input_ids, attention_mask)
        # Compute similarity
        logits = (txt_emb @ img_emb.T).cpu().numpy()
    
    plt.figure(figsize=(10, 8))
    sns.heatmap(logits, cmap='viridis')
    plt.title("Batch Similarity Matrix (Text vs Image)")
    plt.xlabel("Image Index")
    plt.ylabel("Text Index")
    plt.show()

def zero_shot_classification(model, image_tensor, classes, tokenizer):
    model.eval()
    # Prepare text prompts for all classes
    prompts = [f"a photo of a {c}" for c in classes]
    
    encoded_prompts = tokenizer(
        prompts, padding='max_length', truncation=True, max_length=Config.max_length, return_tensors='pt'
    ).to(Config.device)
    
    with torch.no_grad():
        image_features = model.image_encoder(image_tensor.unsqueeze(0).to(Config.device))
        image_embed = model.image_projection(image_features)
        image_embed = F.normalize(image_embed, p=2, dim=-1)
        
        text_features = model.text_encoder(encoded_prompts['input_ids'], encoded_prompts['attention_mask'])
        text_embeds = model.text_projection(text_features)
        text_embeds = F.normalize(text_embeds, p=2, dim=-1)
        
        # Dot product
        similarity = (image_embed @ text_embeds.T)
        probs = similarity.softmax(dim=-1).cpu().numpy()[0]
        
    return classes, probs

# Run Visuals
plot_training_loss(loss_history)
visualize_similarity_matrix(model, train_loader)

# Zero Shot Demo
idx = 10
test_img, label_idx = train_ds.dataset[idx]
classes, probs = zero_shot_classification(model, transform(test_img), train_ds.classes, tokenizer)

plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
plt.imshow(test_img)
plt.title(f"Ground Truth: {train_ds.classes[label_idx]}")
plt.axis('off')

plt.subplot(1, 2, 2)
sns.barplot(x=probs, y=classes)
plt.title("Zero-Shot Prediction Probabilities")
plt.show()