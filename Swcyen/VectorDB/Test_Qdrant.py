# import sys
# sys.path.append('/workspace/competitions/AIC_2025/SIU_ChillOut/Swcyen/VectorDB')
# from QdrantDB import QDRANT
# DB = QDRANT()
# # sys.path.append('/workspace/competitions/AIC_2025/SIU_ChillOut/Main_Source/Utils')
# # from Class.Laion import Laion
# # model = Laion()

from qdrant_client import QdrantClient

client = QdrantClient(url="http://localhost:6333", prefer_grpc=True)
print(client.get_collections())

# DB.addDatabase(
#     collection_name="test_collection_Laion",
#     feature_size=1024,
#     KEYFRAME_FOLDER_PATH="/dataset/AIC_2025/SIU_ChillOut/Frames/Old_frame_2024/video/",
#     FEATURES_PATH=["/dataset/AIC_2025/SIU_ChillOut/Features/Old_features_2024/Laion"])
# # query = model.get_text_features("doll")
# # a = DB.getCollectioninfo()
# # print(a)
# # a = DB.search(
# #     query=query,
# #     k=200
# # )
# print(a)
