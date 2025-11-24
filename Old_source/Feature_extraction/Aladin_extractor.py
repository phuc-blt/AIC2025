import os
import subprocess
import tempfile
import h5py
import torch
from tqdm import tqdm
import numpy as np
def extract(image_paths):
    torch.cuda.empty_cache()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    video_folder = image_paths.split('/')[-1]
    # 1. write image list
    image_list_path = f'/dataset/AIC2024/kitty_dataset/0/Misc/Image_list/{video_folder}.txt'
    count = 0

    with open(image_list_path, 'w') as image_list:
        for image_path in sorted(os.listdir(image_paths)):
            image_list.write(f"{image_path}\n")
            count += 1
    # 2. Run object detector to get visual features
    command = [
        'taskset', '-c', '26-50',
        'python', 'extraction_service/test_sg_net.py',
        '--config-file', 'sgg_configs/vgattr/vinvl_x152c4.yaml',
        '--img_folder', f'/dataset/AIC2024/kitty_dataset/0/Keyframes/{video_folder}/',
        '--file_list_txt', image_list_path,
        '--from_idx', '0', '--to_idx', str(count),
        'TEST.IMS_PER_BATCH', '10',
        'MODEL.WEIGHT', '/workspace/competitions/AIC_2024/SIU_Kitty/Swcyen/CP_CONF/vinvl_vg_x152c4.pth',
        'MODEL.ROI_HEADS.NMS_FILTER', '1',
        'MODEL.ROI_HEADS.SCORE_THRESH', '0.2',
        'DATA_DIR', 'temp_tsv_folder',
        'TEST.IGNORE_BOX_REGRESSION', 'True',
        'MODEL.ATTRIBUTE_ON', 'True',
        'TEST.OUTPUT_FEATURE', 'True',
        'DATASETS.LABELMAP_FILE', '/workspace/competitions/AIC_2024/SIU_Kitty/Swcyen/CP_CONF/VG-SGG-dicts-vgoi6-clipped.json',
        'DATASETS.TEST', '("train.yaml", )',
        'MODEL.DEVICE', str(device),
    ]
    # Set the CUDA_VISIBLE_DEVICES environment variable
    env = os.environ.copy()
    env['CUDA_VISIBLE_DEVICES'] = '1'


    sg_benchmark_path = "/workspace/competitions/AIC_2024/SIU_Kitty/github/scene_graph_benchmark"
    ret = subprocess.run(command, cwd=sg_benchmark_path, check=True, env={**os.environ, 'PYTHONPATH': '.'})

    # 3. Extract ALADIN features
    out_h5_file = f'/dataset/AIC2024/kitty_dataset/0/Misc/h5_files/{video_folder}.h5'
    
    command = [
        'taskset', '-c', '26-50',
        'python', '/workspace/competitions/AIC_2024/SIU_Kitty/github/ALADIN/alad/extraction/extract_visual_features.py',
        '--img_feat_file', f'{sg_benchmark_path}/output/X152C5_test/inference/vinvl_vg_x152c4/predictions.tsv',
        '--eval_model_dir', '/workspace/competitions/AIC_2024/SIU_Kitty/Swcyen/CP_CONF/checkpoint-0132780',
        '--max_seq_length', '400',
        '--max_img_seq_length', '34',
        '--load_checkpoint', '/workspace/competitions/AIC_2024/SIU_Kitty/Swcyen/CP_CONF/best_model_align_and_distill.pth.tar',
        '--features_h5', out_h5_file,
    ]
    env['CUDA_VISIBLE_DEVICES'] = '1'
    aladin_path = "/workspace/competitions/AIC_2024/SIU_Kitty/github/ALADIN"

    ret = subprocess.run(command, cwd=aladin_path, check=True, env=env)

    # 4. return records
    with h5py.File(out_h5_file, 'r') as f:
        image_features = f['features']
        records = np.array(image_features)
        np.save(f'/dataset/AIC2024/kitty_dataset/0/Features/Aladin_features/{video_folder}.npy', records)
    
for video_folder in sorted(os.listdir("/dataset/AIC2024/kitty_dataset/0/Keyframes")):
    if 'low_res' in str(video_folder):
        continue
    if os.path.exists(f"/dataset/AIC2024/kitty_dataset/0/Features/Aladin_features/{video_folder}.npy"):
        continue
    image_paths = f"/dataset/AIC2024/kitty_dataset/0/Keyframes/{video_folder}"    
    extract(image_paths)
