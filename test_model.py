from models import get_resnet50

print("=" * 60)
print("Loading ResNet50...")
print("=" * 60)

model = get_resnet50()

print("\nModel Loaded Successfully!\n")

print(model)