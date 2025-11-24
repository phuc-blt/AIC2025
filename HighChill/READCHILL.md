# 🌐 env #
lavis

# 📋 Task #
Chill: Laion, Combine
Anh: DFN5B, SigLIP
...
save respose whe open port (not only file BashScripTest) (Done)
confic time_respose to save in same file (Done)
fix BashScripRun add some if else to call model run in teminal
    - call single model (Done)
    - command start and stop (Done)
    - 
...

# -------------------------------- 🤔 STATUS 🤔 ------------------------------------------- #
- ✔️ Old FastAPI use Faiss can run: Laion, Combine, DFN5B, SigLIP, SigLIP2, MetaClip, EvaClip, LongClip.

- Meta_Clip, EVA_Clip, LONG_Clip, SigLIP2, DFN5B -> can use BashScripRun to run, stop and BashScripTest to test text in 5 API in the same time
    MetaCLIP: 8594
    EvaCLIP:  8596
    LongCLIP: 8595
    SigLIP2:  85..
    DFN5B:    85..
    Combine:  8597
    Translate:  8598

- All information log when run API are located in: /workspace/competitions/AIC_2025/SIU_ChillOut/HighChill/api_test_logs
- All API access log when start run API are located in: /workspace/competitions/AIC_2025/SIU_ChillOut/HighChill/Logs
- Average time in all 5 model and combine:
    /workspace/competitions/AIC_2025/SIU_ChillOut/HighChill/api_test_logs/average_response_time.json
----------
*NOTE*
How to use bash
- BashScriptRun.sh: /workspace/competitions/AIC_2025/SIU_ChillOut/HighChill/API_Faiss/BashScriptRun.sh
    - Command to run all API: bash /workspace/competitions/AIC_2025/SIU_ChillOut/HighChill/API_Faiss/BashScriptRun.sh start 
    - Command to stop all API: bash /workspace/competitions/AIC_2025/SIU_ChillOut/HighChill/API_Faiss/BashScriptRun.sh stop
    - Command to run 1 model: bash /workspace/competitions/AIC_2025/SIU_ChillOut/HighChill/API_Faiss/BashScriptRun.sh start  model_name
    - Command to stop 1 model: bash /workspace/competitions/AIC_2025/SIU_ChillOut/HighChill/API_Faiss/BashScriptRun.sh stop  model_name
    - Can use more than 1 model in 1 command: bash /workspace/.../BashScriptRun.sh start  model_name model_name
        All model_name can use: (Caplock or nomal are ok)
        - For MetaClip: metaclip
        - For EvaCLIP: evaclip
        - For LongCLIP: longclip
        - For SigLip2: siglip2
        - For DFN5B: dfn5b
        - FOr Combine: combine

- BashScriptTest.sh: /workspace/competitions/AIC_2025/SIU_ChillOut/HighChill/API_Faiss/BashScriptTest.sh
    - Use to open port and test all API with the TEXT allow (not include combine)
----------
- ✔️ Translate_FastAPI can trans well
    -📍: /workspace/competitions/AIC_2025/SIU_ChillOut/HighChill/Translate_FastAPI.py
- 🔎 Test API (processing) 
- Implement Qdrant (processing)
    - API Combine Qdrant (processing)
        -📍: /workspace/competitions/AIC_2025/SIU_ChillOut/HighChill/API_Q/Q_Combine_FastAPI.py
    - API Laion Qdrant can run (but the prediction not gud)
        -📍: /workspace/competitions/AIC_2025/SIU_ChillOut/HighChill/API_Q/Q_Laion_FastAPI.py
        - case: a red car
        - ![ResultTest](ResultTestLaionQdrant.png)

# ------------------------------------------------------------------------------------------ #

# NOTE #
- Edit because error in 📍: /workspace/competitions/AIC_2025/SIU_ChillOut/HighChill/QdrantDB.py
    - (175)(165) query=query,
    - (97)(96) frame_path = os.path.join(KEYFRAME_FOLDER_PATH, video_name)

# 📥 Test API Postman 📤 #
## 🔗 invite link to postman ##
https://app.getpostman.com/join-team?invite_code=1834b2b2026951f924ca53675fb504d4c65acb9971d89f26880847e626e11051&target_code=abca96ba8bd1eb6a14eb527dde186245

# 💻 Tmux #
## Command check: tmux ls
- API
    - MetaCLIP: 8594
    - LongCLIP: 8595
    - EvaCLIP: 8596
    - DFN5B: 85..
    - SigLIP2: 85..
    - Combine: 8597

CUDA_VISIBLE_DEVICES=0 taskset -c 0-25 python 

# Main Model
CUDA_VISIBLE_DEVICES=0 gunicorn -w 3 -k uvicorn.workers.UvicornWorker -b 0.0.0.0:8594 MetaClip_FastAPI:app
CUDA_VISIBLE_DEVICES=2 gunicorn -w 1 -k uvicorn.workers.UvicornWorker -b 0.0.0.0:8595 LONG_CLIP:app
CUDA_VISIBLE_DEVICES=2 gunicorn -w 5 -k uvicorn.workers.UvicornWorker -b 0.0.0.0:8596 EVA_CLIP:app

# Translate
CUDA_VISIBLE_DEVICES=2 gunicorn -w 5 -k uvicorn.workers.UvicornWorker -b 0.0.0.0:8598 Translate_FastAPI:app

# Web
CUDA_VISIBLE_DEVICES=2 gunicorn -w 3 -b 0.0.0.0:8600 server:app

