from tqdm import tqdm
import os
from PIL import Image
import numpy as np
from Laion import Laion

model = Laion()

main_path = "/workspace/competitions/AIC_2024/SIU_Kitty/Swcyen/Autoshot_keyframes/"
for folder in tqdm(sorted(os.listdir(main_path))):
    folder_path = main_path + folder + "/"
    result = []
    for keyframes in tqdm(sorted(os.listdir(folder_path))):
        keyframes_path = folder_path + keyframes
        feet = model.get_image_features(keyframes_path)
        result.append(feet)
    np.save(f"/workspace/competitions/AIC_2024/SIU_Kitty/Ulti/Autoshot_Laion_features/{folder}.npy", result)