基于CNN高光谱遥感图像分类项目code，如何训练数据集，Indianpines，基于pytorch框架实现![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/ab09981fa4a74fc2aff5f87072f7af26.png)
基于pytorch框架实现![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/e975cf7a67c74951845fa5c59da3c71e.png)基于CNN高光谱遥感图像分类项目代码
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/153b1eafd0b843388bf7950dc59c52ac.png)
基于PyTorch框架实现一个高光谱遥感图像分类项目，并使用Indian Pines数据集。印度Pines数据集_——含166类地物类型和220个波段的光谱信息。

## 文章代码及内容仅供参考！

### 环境准备

确保您已经安装了以下软件和库：
- Python 3.8 或更高版本
- PyTorch 1.9 或更高版本
- torchvision 0.10 或更高版本
- numpy
- matplotlib
- scikit-learn
- scipy

使用以下命令安装所需的Python库：

```bash
pip install torch torchvision numpy matplotlib scikit-learn scipy
```

### 数据集准备

印度Pines数据集可以从[官方网站](http://www.ehu.es/ccwintco/index.php/Hyperspectral_Remote_Sensing_Scenes#Indiana_University_Purdue_University-Indianapolis)下载。下载后，解压文件并将其放置在合适的位置。

#### 数据集结构

假设数据集解压后的目录结构如下：

```
datasets/
└── indian_pines/
    ├── Indian_pines_corrected.mat
    └── Indian_pines_gt.mat
```

### 数据预处理

我们需要加载数据集并进行必要的预处理，包括归一化、PCA降维（可选）、划分训练集和测试集等。

#### 加载数据集

```python
[<title="Load and Preprocess Indian Pines Dataset">]
import os
import numpy as np
import scipy.io as sio
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

class HyperspectralDataset(Dataset):
    def __init__(self, data, labels, transform=None):
        self.data = data
        self.labels = labels
        self.transform = transform

    def __len__(self):
        return self.data.shape[0]

    def __getitem__(self, idx):
        sample = self.data[idx]
        label = self.labels[idx]
        
        if self.transform:
            sample = self.transform(sample)
        
        return sample, label

def load_indian_pines_data(data_path, gt_path, apply_pca=False, n_components=50):
    # Load data
    data = sio.loadmat(data_path)['indian_pines_corrected']
    gt = sio.loadmat(gt_path)['indian_pines_gt']

    # Flatten the data and GT
    data_flat = data.reshape(-1, data.shape[-1])
    gt_flat = gt.flatten()

    # Remove unlabeled pixels (label == 0)
    mask = gt_flat > 0
    data_flat = data_flat[mask]
    gt_flat = gt_flat[mask] - 1  # Convert to zero-indexed

    # Normalize data
    scaler = StandardScaler()
    data_flat_normalized = scaler.fit_transform(data_flat)

    # Apply PCA if specified
    if apply_pca:
        pca = PCA(n_components=n_components)
        data_flat_reduced = pca.fit_transform(data_flat_normalized)
    else:
        data_flat_reduced = data_flat_normalized

    # Reshape back to original shape minus unlabeled pixels
    num_bands = data_flat_reduced.shape[1]
    data_shape = (np.sum(mask), num_bands)
    data_reduced = data_flat_reduced.reshape(data_shape)

    # Split into training and testing sets
    X_train, X_test, y_train, y_test = train_test_split(data_reduced, gt_flat, test_size=0.2, random_state=42, stratify=gt_flat)

    return X_train, X_test, y_train, y_test

# Load dataset
data_path = '../datasets/indian_pines/Indian_pines_corrected.mat'
gt_path = '../datasets/indian_pines/Indian_pines_gt.mat'

X_train, X_test, y_train, y_test = load_indian_pines_data(data_path, gt_path, apply_pca=True, n_components=50)

# Create datasets and dataloaders
train_dataset = HyperspectralDataset(X_train, y_train, transform=torch.tensor)
test_dataset = HyperspectralDataset(X_test, y_test, transform=torch.tensor)

train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False)
```

### 构建CNN模型

我们将构建一个简单的卷积神经网络来对高光谱数据进行分类。

```python
[<title="CNN Model for Hyperspectral Classification">]
import torch
import torch.nn as nn
import torch.nn.functional as F

class SimpleCNN(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim):
        super(SimpleCNN, self).__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim // 2)
        self.fc3 = nn.Linear(hidden_dim // 2, output_dim)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = self.fc3(x)
        return x

# Define model parameters
input_dim = X_train.shape[1]
hidden_dim = 256
output_dim = len(np.unique(y_train))

model = SimpleCNN(input_dim, hidden_dim, output_dim)
```

### 训练代码

接下来，我们将编写训练代码以训练我们的模型。

```python
[<title="Training Code for CNN on Hyperspectral Data">]
import torch.optim as optim
from sklearn.metrics import classification_report, accuracy_score

# Define loss function and optimizer
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

# Training loop
num_epochs = 100
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)

for epoch in range(num_epochs):
    model.train()
    running_loss = 0.0
    
    for inputs, labels in train_loader:
        inputs = inputs.float().to(device)
        labels = labels.long().to(device)
        
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item()
    
    avg_loss = running_loss / len(train_loader)
    print(f"Epoch [{epoch+1}/{num_epochs}], Train Loss: {avg_loss:.4f}")

    # Evaluation on validation set
    model.eval()
    correct = 0
    total = 0
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for inputs, labels in test_loader:
            inputs = inputs.float().to(device)
            labels = labels.long().to(device)
            
            outputs = model(inputs)
            _, predicted = torch.max(outputs.data, 1)
            
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    
    accuracy = correct / total
    print(f"Epoch [{epoch+1}/{num_epochs}], Test Accuracy: {accuracy:.4f}")
    
    # Print classification report
    print(classification_report(all_labels, all_preds, target_names=[str(i) for i in range(output_dim)]))
```

### 模型评估

在训练过程中，计算了准确率和其他指标。为了更好地可视化模型性能，我们可以绘制混淆矩阵。

```python
[<title="Confusion Matrix Visualization">]
from sklearn.metrics import confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt

# Compute confusion matrix
conf_mat = confusion_matrix(all_labels, all_preds)

# Plot confusion matrix
plt.figure(figsize=(20, 16))
sns.heatmap(conf_mat, annot=True, fmt='d', cmap='Blues', xticklabels=[str(i) for i in range(output_dim)], yticklabels=[str(i) for i in range(output_dim)])
plt.xlabel('Predicted')
plt.ylabel('True')
plt.title('Confusion Matrix')
plt.show()
```

### 总结

通过上述步骤，我们可以构建一个基于PyTorch的高光谱遥感图像分类系统，使用印度Pines数据集进行训练和评估。以下是所有相关的代码文件：

1. **数据加载和预处理** (`load_and_preprocess.py`)
2. **CNN模型实现** (`simple_cnn.py`)
3. **训练代码** (`training_code.py`)
4. **混淆矩阵可视化** (`confusion_matrix.py`)


