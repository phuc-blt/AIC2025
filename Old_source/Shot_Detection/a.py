import json
import cv2
import random
from shot_detecion_selector import ShotDetection
from io_setup import setup_video_path, SceneJsonLoader, CutKeyFrameLoader
import os
from typing import Dict, List, Any
import cv2
import json
import numpy as np

#TODO: set up cut shot from video folder and structure the output in json format
# Get all video files in the input folder
input_folder = "/dataset/AIC2024/original_dataset/0/videos/"

input_dir = "/dataset/AIC2024/original_dataset/0/videos/"
all_video_paths = setup_video_path("/dataset/AIC2024/original_dataset/0/videos/")
model = ShotDetection('autoshot')
prediction_scenes = model.run_model(video_path_dict=all_video_paths)
# Load the JSON file containing start and end frames of each shot
sceneJson_dir = "/workspace/competitions/AIC_2024/SIU_Kitty/github/Shot_Detection/output_sample/"
os.makedirs(sceneJson_dir, exist_ok=True)
json_handling = SceneJsonLoader(
    prediction_scenes,
    sceneJson_dir
)
json_handling.save_results()
# frames = json.load(open("/workspace/competitions/AIC_2024/SIU_Kitty/github/Shot_Detection/output_sample/SceneJson/L01_V001.json"))

# Open the video file
# video_path = "/workspace/competitions/AIC_2024/SIU_Kitty/github/Shot_Detection/input_sample/L01_V001.mp4"
# cap = cv2.VideoCapture(video_path)

# # Get the frame rate of the video
# frame_rate = cap.get(cv2.CAP_PROP_FPS)

# scenes = []
# current_scene = []
# current_duration = 0

# # Function to randomly select a scene duration between 5 and 20 seconds
# def get_random_duration():
#     return random.uniform(5, 20)

# target_duration = get_random_duration()

# for shot in frames:
#     start_frame = shot[0]
#     end_frame = shot[1]
#     duration = (end_frame - start_frame) / frame_rate  # Duration in seconds

#     # Check if adding this shot would exceed the target random duration
#     if current_duration + duration <= target_duration:
#         current_scene.append(shot)
#         current_duration += duration
#     else:
#         # Save the current scene and start a new one
#         scenes.append(current_scene)
#         current_scene = [shot]
#         current_duration = duration
#         target_duration = get_random_duration()  # Get a new random duration for the next scene

# # Don't forget to save the last scene if it has any shots
# if current_scene:
#     scenes.append(current_scene)

# # Iterate over the scenes and save each as a video file
# for i, scene in enumerate(scenes):
#     start_frame = scene[0][0]
#     end_frame = scene[-1][1]
    
#     output_path = f"/workspace/competitions/AIC_2024/SIU_Kitty/github/Shot_Detection/output_sample/scene/scene_{i+1}_{start_frame}_{end_frame}.mp4"
#     fourcc = cv2.VideoWriter_fourcc(*'mp4v')
#     output_video = cv2.VideoWriter(output_path, fourcc, frame_rate, (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
#                                                                     int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))))
    
#     # Set the video to the start frame
#     cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

#     # Write the frames to the output video
#     for frame_number in range(start_frame, end_frame + 1):
#         ret, frame = cap.read()
#         if not ret:
#             break
#         output_video.write(frame)

#     # Release the VideoWriter object
#     output_video.release()

# # Release the VideoCapture object
# cap.release()
