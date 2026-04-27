# PyTorch Modular Training Pipeline

A modular, reusable PyTorch pipeline for image classification tasks. The project is structured around four focused helper modules that together cover the full ML workflow: data loading, training & evaluation, prediction, and model persistence.

---

## Project Structure

```
.
├── setup_data.py        # DataLoader creation with ImageFolder
├── train_test.py        # Training and evaluation step functions
├── make_prediction.py   # Single-image inference and visualization
├── save_model.py        # Model state_dict persistence
└── README.md
```

---

## Modules

### `setup_data.py` — Data Loading
Creates `train` and `test` DataLoaders from a directory structured for `torchvision.datasets.ImageFolder`.  
Returns `(train_dataloader, test_dataloader, class_names)`.

**Expected directory structure:**
```
data/
├── train/
│   ├── class_a/
│   └── class_b/
└── test/
    ├── class_a/
    └── class_b/
```

---

### `train_test.py` — Training & Evaluation
Contains three functions:

| Function | Description |
|---|---|
| `train_step()` | Runs one epoch of training, returns avg loss & accuracy |
| `test_step()` | Runs one epoch of evaluation under `inference_mode` |
| `train()` | Orchestrates the full training loop over N epochs |

The `train()` function returns a `results` dict with keys `train_loss`, `train_acc`, `test_loss`, `test_acc` — ready for plotting.

---

### `make_prediction.py` — Inference & Visualization
`transform_predict()` loads a single image from disk, applies transforms (custom or default ImageNet normalization), runs a forward pass, and displays the image with predicted class and confidence via `matplotlib`.

**Default transform:** Resize → ToTensor → ImageNet Normalize (`mean=[0.485, 0.456, 0.406]`)

---

### `save_model.py` — Model Persistence
`save_model()` saves only the model's `state_dict` (weights) to a target directory, creating the directory if it does not exist.

> **Note:** Only weights are saved, not the model architecture. You must re-instantiate the model class before loading.

---

## Requirements

```
torch
torchvision
matplotlib
Pillow
```

Install with:

```bash
pip install torch torchvision matplotlib Pillow
```

---

## Quick Start

```python
from setup_data import create_dataloaders
from train_test import train
from save_model import save_model
from torchvision import transforms

# 1. Define transforms
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

# 2. Create dataloaders
train_dl, test_dl, class_names = create_dataloaders(
    train_dir="data/train",
    test_dir="data/test",
    transform=transform,
    batch_size=32
)

# 3. Train
results = train(model, train_dl, test_dl, optimizer, epochs=10)

# 4. Save
save_model(model, target_dir="models", model_name="my_model.pth")
```

---

## Known Issues

- In `setup_data.py`, the test DataLoader currently uses `train_data` as its dataset — this should be `test_data`.
- `make_prediction.py` requires `torch`, `torchvision`, and `device` to be imported/defined in the calling scope (they are missing from the module-level imports).

---

---
---

# PyTorch Modular Training Pipeline (Türkçe)

Görüntü sınıflandırma görevleri için modüler, yeniden kullanılabilir bir PyTorch pipeline'ı. Proje, tam ML iş akışını kapsayan dört odaklı yardımcı modül etrafında yapılandırılmıştır: veri yükleme, eğitim & değerlendirme, tahmin ve model kaydetme.

---

## Proje Yapısı

```
.
├── setup_data.py        # ImageFolder ile DataLoader oluşturma
├── train_test.py        # Eğitim ve değerlendirme fonksiyonları
├── make_prediction.py   # Tekli görüntü çıkarımı ve görselleştirme
├── save_model.py        # Model state_dict kaydetme
└── README.md
```

---

## Modüller

### `setup_data.py` — Veri Yükleme
`torchvision.datasets.ImageFolder` için uygun dizin yapısından `train` ve `test` DataLoader'ları oluşturur.  
`(train_dataloader, test_dataloader, class_names)` döndürür.

**Beklenen dizin yapısı:**
```
data/
├── train/
│   ├── sinif_a/
│   └── sinif_b/
└── test/
    ├── sinif_a/
    └── sinif_b/
```

---

### `train_test.py` — Eğitim & Değerlendirme
Üç fonksiyon içerir:

| Fonksiyon | Açıklama |
|---|---|
| `train_step()` | Bir epoch eğitim çalıştırır, ortalama kayıp & doğruluk döndürür |
| `test_step()` | `inference_mode` altında bir epoch değerlendirme çalıştırır |
| `train()` | N epoch boyunca tam eğitim döngüsünü yönetir |

`train()` fonksiyonu, grafik çizmeye hazır `train_loss`, `train_acc`, `test_loss`, `test_acc` anahtarlarına sahip bir `results` dict'i döndürür.

---

### `make_prediction.py` — Çıkarım & Görselleştirme
`transform_predict()` diskten tek bir görüntü yükler, dönüşümler uygular (özel veya varsayılan ImageNet normalizasyonu), bir ileri geçiş çalıştırır ve tahmin edilen sınıfı ve güven skorunu `matplotlib` aracılığıyla görüntüler.

**Varsayılan dönüşüm:** Yeniden boyutlandır → ToTensor → ImageNet Normalize (`mean=[0.485, 0.456, 0.406]`)

---

### `save_model.py` — Model Kaydetme
`save_model()`, yalnızca modelin `state_dict`'ini (ağırlıklarını) hedef dizine kaydeder; dizin mevcut değilse oluşturur.

> **Not:** Yalnızca ağırlıklar kaydedilir, model mimarisi kaydedilmez. Yüklemeden önce model sınıfını yeniden örneklemeniz gerekir.

---

## Gereksinimler

```
torch
torchvision
matplotlib
Pillow
```

Yükleme:

```bash
pip install torch torchvision matplotlib Pillow
```

---

## Hızlı Başlangıç

```python
from setup_data import create_dataloaders
from train_test import train
from save_model import save_model
from torchvision import transforms

# 1. Dönüşümleri tanımla
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

# 2. DataLoader'ları oluştur
train_dl, test_dl, class_names = create_dataloaders(
    train_dir="data/train",
    test_dir="data/test",
    transform=transform,
    batch_size=32
)

# 3. Eğit
results = train(model, train_dl, test_dl, optimizer, epochs=10)

# 4. Kaydet
save_model(model, target_dir="models", model_name="my_model.pth")
```

---

## Bilinen Sorunlar

- `setup_data.py` içinde test DataLoader'ı şu an `test_data` yerine `train_data` kullanıyor — bu bir bug'dır, düzeltilmesi gerekir.
- `make_prediction.py`, `torch`, `torchvision` ve `device`'ın çağıran scope'ta tanımlı olmasını bekler (modül düzeyinde import'lar eksik).