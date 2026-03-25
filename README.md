# CIFAR-10 Image Classifier


Custom CNN built from scratch with PyTorch, trained on CIFAR-10.

## 🚀 Live Model Serving

This project includes a Gradio-powered web app for live image classification. You can launch an interactive demo locally to upload your own images and see predictions in real time.

### How to Run the Demo

1. Make sure you have the trained model weights (`best_cnn.pth`) in the project folder.

2. Install dependencies:
	```bash
	pip install torch torchvision gradio numpy pillow
	# or
	pip install -r requirements.txt
	```

3. Start the Gradio app:
	```bash
	python app.py
	```

4. Open the provided local URL in your browser to use the classifier interactively.

> **Note:** The model expects 32×32 images (CIFAR-10 size). For best results, use clean, centered images.

---

### (Optional) Using a Virtual Environment

**With Python venv:**
```bash
python -m venv venv
# Activate on Windows:
venv\Scripts\activate
# Activate on macOS/Linux:
source venv/bin/activate

pip install -r requirements.txt
```

**With Anaconda:**
```bash
conda create -n cifar10-cnn python=3.10
conda activate cifar10-cnn
pip install -r requirements.txt
```

## Architecture
- 3 convolutional blocks: `Conv2d → BatchNorm2d → ReLU → Conv2d → BatchNorm2d → ReLU → MaxPool2d`
- Channel progression: 3 → 32 → 64 → 128
- Global average pooling → fully connected head with Dropout(0.4)

## Training
- Dataset: CIFAR-10 (50k train / 10k test, 10 classes)
- Optimizer: Adam with weight decay (L2 regularization)
- Scheduler: CosineAnnealingLR over 30 epochs
- Augmentation: RandomCrop, RandomHorizontalFlip, ColorJitter
- Test accuracy: ~88%
