import torch
from PIL import Image
from torchvision import transforms

from model_builder import ModelBuilder

def load_model(checkpoint_path, num_classes, device):
    builder = ModelBuilder(num_classes=num_classes, device=device)
    model = builder.build_resnet18(pretrained=True, freeze_backbone=False)
    model.load_state_dict(torch.load(checkpoint_path))
    model.eval()
    return model

def get_eval_transform():
    return transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        ),
    ])

def predict_image(path, model, class_names, device, eval_transform):
    image = Image.open(path).convert("RGB")
    image_tensor = eval_transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        output = model(image_tensor)
        probabilities = torch.softmax(output, dim=1)
        confidence, predicted_idx = torch.max(probabilities, 1)

    predicted_class = class_names[predicted_idx.item()]
    return predicted_class, confidence.item(), probabilities.squeeze().cpu().numpy()