from tqdm import tqdm
import os
import numpy as np
from Class.SigLIP import SigLIP

model = SigLIP()

main_path = "/workspace/competitions/AIC_2024/SIU_Kitty/Swcyen/Autoshot_keyframes/"
for folder in tqdm(sorted(os.listdir(main_path))):
    if folder+'.npy' in os.listdir("/workspace/competitions/AIC_2024/SIU_Kitty/Ulti/Autoshot_SigLIP_features/"):
        continue
    folder_path = main_path + folder + "/"
    result = []
    for keyframes in tqdm(sorted(os.listdir(folder_path))):
        keyframes_path = folder_path + keyframes
        feet = model.get_image_features(keyframes_path)
        result.append(feet)
    np.save(f"/workspace/competitions/AIC_2024/SIU_Kitty/Ulti/Autoshot_SigLIP_features/{folder}.npy", result)
