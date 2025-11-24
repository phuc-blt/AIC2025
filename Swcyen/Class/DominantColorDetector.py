import cv2
import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
import webcolors
import sys
sys.path.append("/workspace/competitions/AIC_2025/SIU_ChillOut/Swcyen/Playground")

class DominantColorDetector:
    """
    Use to get dominant color of image, then map soround pixel with it for image grid filter (if we plan to use it)
    Input: image_path (str)
    Output: Image mapped, detected color
    """
    
    def __init__(self, folder_path):
        self.folder_path = folder_path
    def closest_color_name(self, rgb_tuple):
        min_colours = {}
        for name in webcolors.names("css3"):
            r_c, g_c, b_c = webcolors.name_to_rgb(name)
            rd = (r_c - rgb_tuple[0]) ** 2
            gd = (g_c - rgb_tuple[1]) ** 2
            bd = (b_c - rgb_tuple[2]) ** 2
            min_colours[(rd + gd + bd)] = name
        return min_colours[min(min_colours.keys())]



    def load_image(self, image_path):
        img = cv2.imread(image_path)
        if img is None:
            raise ValueError(f"Image not found at: {image_path}")
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        return img

    def get_colors_kmeans(self, image, n_colors=8):
        img_data = image.reshape((-1, 3))
        kmeans = KMeans(n_clusters=n_colors, n_init="auto")
        kmeans.fit(img_data)
        colors = kmeans.cluster_centers_.astype(int)
        counts = np.bincount(kmeans.labels_)
        return colors, counts, kmeans

    def save_colors_to_txt(self, colors, counts, txt_path="output.txt"):
        with open(txt_path, "w") as f:
            f.write("🎨 Detected Colors with Names:\n")
            for i, (color, count) in enumerate(zip(colors, counts), 1):
                rgb = tuple(color)
                name = self.closest_color_name(rgb)
                f.write(f"{i:>2}. RGB{rgb} — {count} pixels — Closest name: {name}\n")
        print(f"📄 Saved color data with names to: {txt_path}")


    def recreate_segmented_image(self, image, kmeans, output_path="segmented.png"):
        img_data = image.reshape((-1, 3))
        labels = kmeans.predict(img_data)
        clustered_img = kmeans.cluster_centers_[labels].reshape(image.shape).astype(np.uint8)
        plt.imsave(output_path, clustered_img)
        print(f"🧩 Saved segmented image to: {output_path}")

    def do_dominat_color(self, image_path, output_image="/workspace/competitions/AIC_2025/SIU_ChillOut/Swcyen/Playground/colors_detected.png", output_txt="/workspace/competitions/AIC_2025/SIU_ChillOut/Swcyen/Playground/output.txt", segmented_path="/workspace/competitions/AIC_2025/SIU_ChillOut/Swcyen/Playground/segmented.png"):
        image = self.load_image(image_path)
        colors, counts, kmeans = self.get_colors_kmeans(image, n_colors=8)

        print("🎨 Detected RGB Colors:")
        for i, (color, count) in enumerate(zip(colors, counts), 1):
            print(f"{i:>2}. RGB{tuple(color)} — {count} pixels")

        self.save_colors_to_txt(colors, counts, output_txt)
        self.recreate_segmented_image(image, kmeans, segmented_path)
        

