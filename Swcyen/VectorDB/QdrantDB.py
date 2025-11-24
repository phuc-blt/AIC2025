from qdrant_client import QdrantClient, models
from qdrant_client.models import Distance, VectorParams, PointStruct
from tqdm import tqdm
import os
import numpy as np
import ujson
import time

from typing import List, Optional, Any

class QDRANT:
    """
    Initializes a connection to a Qdrant database and provides methods for managing and querying a vector database.
    Args:
        collection_name (str, required): The name of the collection to be used in the Qdrant database.
        timeout (int, optional): The timeout for operations in seconds. Defaults to 1800 seconds (30 minutes).
    """
    def __init__(self, collection_name=None, timeout=1800):
        self.timeout = timeout
        self.collection_name = collection_name
        
        self.client = QdrantClient(
            url="http://0.0.0.0:6333",
            port=None,
            prefer_grpc=True,
            timeout=self.timeout
        )
        print("QDRANT Connection Success")
    def addDatabase(self, collection_name: str, 
                    feature_size: int, 
                    KEYFRAME_FOLDER_PATH: str, 
                    FEATURES_PATH: List[str], 
                    # FPS_PATH: List[str]
                    ):
        """
        Add a database to Qdrant.

        Args:
            collection_name (str): The name of the collection.
            feature_size (int): The size of the feature vectors.
            KEYFRAME_FOLDER_PATH (str): The path to the keyframe folder.
            FEATURES_PATH (List[str]): The paths to the feature files.

        Returns:
            _type_: _description_

        Raises:
            Exception: If the collection already exists, it will be deleted and recreated.
        """
        self.collection_name = collection_name
        self.size = feature_size
        
        ### This shit is use for fps, default to 30
        # dict_fps = {}
        # for dict_fps_path in FPS_PATH:
        #     with open(dict_fps_path, encoding='utf-8-sig') as json_file:
        #         dict_fps_append = ujson.load(json_file)
        #     dict_fps = dict_fps | dict_fps_append
        # logger.info("FPS Dict Loaded")
        
        if self.client.collection_exists(collection_name=collection_name):
            print("Collection existed, deleting...")
            self.client.delete_collection(collection_name=self.collection_name)
        
        self.client.create_collection(
            collection_name=collection_name,
            vectors_config=VectorParams(
                size=feature_size,
                distance=Distance.COSINE,
                quantization_config=models.BinaryQuantization(
                    binary=models.BinaryQuantizationConfig(always_ram=True),
                )
            ),
            on_disk_payload=True,
            shard_number=96,
            optimizers_config=models.OptimizersConfigDiff(default_segment_number=64)
        )
        
        print("Collection Created!")

        print("Inserting Data...")

        struct_id = 0
        
        for idx_folder, folder_path in enumerate(FEATURES_PATH):
            insert_points = []
            
            for feat_npy in tqdm(sorted(os.listdir(folder_path))):
                video_name = feat_npy.split('.')[0]
                npy_path = os.path.join(folder_path, feat_npy)

                # lazy‐load the entire feature array, then batch‐cast & reshape
                feats_arr = np.load(npy_path, mmap_mode='r')
                vectors = feats_arr.astype('float32').reshape(-1, feats_arr.shape[-1])

                # prepare frame list and pre‐parsed frame numbers
                frame_path = (
                    KEYFRAME_FOLDER_PATH
                    # + str(idx_folder)
                    # + "/frames/"
                    # + SPLIT_NAME
                    # + "/Keyframes_"
                    # + video_name.split("_")[0]
                    # + "/keyframes/"
                    + video_name
                )
                frame_list = sorted(os.listdir(frame_path))
                frame_nums = [int(fn.replace(".jpg", "")) for fn in frame_list]
                
                fps = 30  # Default FPS
                base_id = struct_id

                # build all PointStructs in one go
                points = [
                    PointStruct(
                        id=base_id + idx,
                        vector=vec,
                        payload={
                            "idx_folder": idx_folder,
                            "video_name": video_name + ".mp4",
                            "frame_name": frm,
                            "fps": fps,
                        },
                    )
                    for idx, (vec, frm) in enumerate(zip(vectors, frame_nums))
                ]

                insert_points.extend(points)
                struct_id += len(points)

            operation_info = self.client.upsert(
                collection_name=self.collection_name,
                wait=False,
                points=insert_points
            )
            print(f"Dataset Insert Completed {str(int(idx_folder)+1)}/{len(FEATURES_PATH)}")
        print("Cleaning up dictionary")

        print("Creating index...")

        self.client.create_payload_index(
            collection_name=self.collection_name,
            field_name="video_name",
            field_schema=models.KeywordIndexParams(
                type="keyword",
                on_disk=True,
            ),
        )
        
        self.client.create_payload_index(
            collection_name=self.collection_name,
            field_name="frame_name",
            field_schema=models.IntegerIndexParams(
                type=models.IntegerIndexType.INTEGER,
                on_disk=True,
            ),
        )

        print("Create payload index complete")

        return operation_info

    def search(self, 
               query: List[float], 
               k: int = 100):
        """
        This function searches the Qdrant database for the nearest neighbors of a given query vector.
        Args:
            query (List[float]): The extracted feature from the query .
            k (int, optional): The number of nearest neighbors to return. Defaults to 100
        """
        # Call the Qdrant client to query points in the collection
        search_results = self.client.query_points(
            collection_name=self.collection_name,
            query=query[0].tolist(),
            timeout=self.timeout,
            limit=int(k),
        ).points
        
        print("Search completed")  
        return_result = []
        
        # Iterate through the search results and extract relevant information
        for item in search_results:
            for idx, field in enumerate(item):
                if idx == 0:
                    key = str(field[1])
                elif idx == 2:
                    score = str(field[1])
                elif idx == 3:
                    idx_folder = str(field[1]['idx_folder'])
                    video_name = str(field[1]['video_name'])
                    keyframe_id = str(field[1]['frame_name'])
                    fps = str(field[1]['fps'])
            # Create a dictionary to store the result        
            result = {
                "key": key,
                "idx_folder": idx_folder,
                "video_name": video_name,
                "keyframe_id": keyframe_id,
                "fps": fps,
                "score": score,
            }
            return_result.append(result) 
        return return_result

    def deleteDatabase(self):
        """Delete the collection from the Qdrant database."""
        self.client.delete_collection(collection_name=self.collection_name)

    def getCount(self):
        """Get the number of items in the collection."""
        for idx, item in enumerate(self.client.get_collection(collection_name=self.collection_name)):
            if idx == 4:
                return int(item[1])
        return 0