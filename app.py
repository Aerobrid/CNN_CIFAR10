
import torch
import torch.nn as nn
import torchvision.transforms as transforms
import gradio as gr
import numpy as np
from PIL import Image

 # Device and constants
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

CLASS_NAMES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck"
]

CIFAR_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR_STD = (0.2470, 0.2435, 0.2616)

 # Model definition (must match training)
class CNN(nn.Module):
    def __init__(self, num_classes: int = 10):
        super().__init__()

        def conv_block(in_ch, out_ch):
            # Two conv layers + batchnorm + relu + maxpool
            return nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(out_ch),
                nn.ReLU(inplace=True),
                nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(out_ch),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2, 2),
            )

        self.features = nn.Sequential(
            conv_block(3, 32),
            conv_block(32, 64),
            conv_block(64, 128),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.4),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        x = self.pool(x)
        x = self.classifier(x)
        return x


# Load model weights
model = CNN(num_classes=10).to(DEVICE)
# Use weights_only=True for security and future compatibility
model.load_state_dict(torch.load("best_cnn.pth", map_location=DEVICE, weights_only=True))
model.eval()

# Preprocessing (same as eval_transform in training)
transform = transforms.Compose([
    transforms.Resize((32, 32)),  # CIFAR-10 expects 32x32
    transforms.ToTensor(),
    transforms.Normalize(CIFAR_MEAN, CIFAR_STD),
])

# Inference function
def predict(image: Image.Image) -> dict:
    """
    Takes a PIL image, returns a dict of {class: confidence}.
    Gradio's Label component reads this format natively.
    """
    if image is None:
        return {cls: 0.0 for cls in CLASS_NAMES}

    tensor = transform(image).unsqueeze(0).to(DEVICE)  # (1, 3, 32, 32)
    with torch.no_grad():
        logits = model(tensor)
        probs = torch.softmax(logits, dim=1)[0].cpu().numpy()
    return {CLASS_NAMES[i]: float(probs[i]) for i in range(len(CLASS_NAMES))}


# Gradio Web UI
with gr.Blocks(title="CIFAR-10 CNN Classifier") as demo:
    gr.Markdown(
        """
        # CIFAR-10 Image Classifier
        
        <div style="font-size:1.1em;">
        Custom CNN trained from scratch with PyTorch.<br>
        <b>Upload any image</b> and the model will classify it into one of 10 categories.<br>
        <br>
        <b>Classes:</b> airplane · automobile · bird · cat · deer · dog · frog · horse · ship · truck
        <br><br>
        <span style='color:#d97706;'>⚠️ Model was trained on 32×32 images — works best on clean, centered subjects.</span>
        </div>
        """,
        elem_id="header_md"
    )


    with gr.Row():
        with gr.Column():
            image_input = gr.Image(
                type="pil",
                label="Upload Image",
                sources=["upload", "clipboard"],
                elem_id="image_input"
            )
            submit_btn = gr.Button("Classify", variant="primary")

        with gr.Column():
            label_output = gr.Label(num_top_classes=5, label="Top Predictions")

    # Working examples block for user-provided images
    gr.Examples(
        examples=[
            ["examples/cat.jpg"],
            ["examples/airplane.jpg"],
            ["examples/dog.jpeg"]
        ],
        inputs=image_input,
        label="Try an example"
    )

    submit_btn.click(fn=predict, inputs=image_input, outputs=label_output)
    image_input.change(fn=predict, inputs=image_input, outputs=label_output)

if __name__ == "__main__":
    demo.launch()
