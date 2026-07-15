from dataset import BuildingDataset

print("=" * 50)
print("Testing Dataset")
print("=" * 50)

dataset = BuildingDataset("dataset.csv")

print("Total Images:", len(dataset))

image, label = dataset[0]

print("Image Shape:", image.shape)
print("Label:", label)