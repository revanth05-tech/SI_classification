import pandas as pd
import matplotlib.pyplot as plt
import os

results = {
    "Model": ["CNN (Clean)", "VGG16", "ResNet50"],
    "Test Accuracy": [89.15, 98.45, 99.40]
}

df = pd.DataFrame(results)

os.makedirs("results", exist_ok=True)

df.to_csv("results/model_comparison.csv", index=False)

print("\nModel Comparison:")
print(df.to_string(index=False))

plt.figure(figsize=(8, 5))
plt.bar(df["Model"], df["Test Accuracy"])
plt.ylabel("Test Accuracy (%)")
plt.title("Satellite Image Classification - Model Comparison")
plt.ylim(0, 100)
plt.savefig("results/model_comparison.png")
plt.show()
