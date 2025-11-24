import os
import sys
import numpy as np
from tqdm import tqdm

# Add parent path for module imports
sys.path.append("/workspace/competitions/AIC_2025/SIU_ChillOut/phuc")
from Models.encoder_metaclip import MetaCLIP_Encoder

# ======= CONFIGURATION =======
image_folder = "/dataset/AIC_2025/SIU_Pumpking/autoshot_fix/1/frames/autoshot/Keyframes_K18/keyframes/K18_V027/"
save_path = "/dataset/AIC_2025/SIU_ChillOut/Feature/MetaCLIP/K18_V027.npy"
os.makedirs(os.path.dirname(save_path), exist_ok=True)

# Initialize encoder
encoder = MetaCLIP_Encoder()

# Get image files
image_files = sorted([
    f for f in os.listdir(image_folder)
    if f.lower().endswith((".jpg", ".jpeg", ".png"))
])

if not image_files:
    print(f"⚠️ No images found in {image_folder}")
    sys.exit(0)

# Extract features
results = []
for image_name in tqdm(image_files, desc="🖼️ Extracting Features"):
    image_path = os.path.join(image_folder, image_name)
    try:
        features = encoder.get_image_features(image_path)
        results.append(features)
    except Exception as e:
        print(f"⚠️ Failed to process {image_path}: {e}")

# Save to .npy file
np.save(save_path, results)
print(f"✅ Saved {len(results)} embeddings to {save_path}")
