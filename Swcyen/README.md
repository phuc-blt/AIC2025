# Shit i use:
- Env:
    + lavis
    + Utils_Swcyen
# Shit i have to code
- Sceen spliter codes (Sliding window for checking duplicated scene)
- Qdrant class code (need to add text (OB and such) to it)
- S2T (working)
- DRES
- Dominant color detection
# Guiding you guys through my shitty code
- QdrantDB.py (this code is a class, it's in class folder):
    - Let's start with a few note:
        + The collection name is important becasue we can preload feature and image path to the DB, everytime we search, we just need to use that collection name and dont have to rerun the addDatabase function, save time and such, i'll add an update function later
        + You guys should create an API for this DB alone, using all the provided class, to 
            A: create, update, delete DB on call (like when we want to test shit asap)
            B: Giving other model access throught this DB reduce the amount of file you guys need to code (hopefully)
        + When search DB search function only work on single layer embedding (a list) so:
            1: Extract the embedding using the model that match with the collection let's call that variable X
            2: use X[0].tolist() self explain
        + Search function return on a list contain k dict (k = amount is item we want the db to return)
    - Real shit (how thing work):
        + Shit start at init: We add collection_name to the class init call
        + When api start it should create amount of collection equal to amount of embedding models we use
        + When search: use the collection_name and embedding that is extracted from the query
    - Check /workspace/competitions/AIC_2025/SIU_ChillOut/Swcyen/VectorDB/Test_Qdrant.py for example run


# 🔌 DRES API Usage Guide (v2)

This guide explains how to interact with the DRES (Distributed Retrieval Evaluation Server) **v2 API** to:

- Authenticate (`/login`)
- List evaluations (`/client/evaluation/list`)
- Submit answers (`/submit/{evaluationId}`)

Useful for automated benchmarking tools, submission clients, or your own Python scripts.
---

## 🛠️ Base URL

All requests go through DRES instance:
https://api.siu.edu.vn/siu_chillout_1
---

## 🔐 1. Login

**Endpoint:**
https://api.siu.edu.vn/siu_chillout_1/api/v2/login
type: POST

**Request Body (JSON):**

```json
{
  "username": "your_username",
  "password": "your_password"
}
```
**Response:**
```json
{
  "sessionId": "abcdef1234567890"
}
```
This sessionId is required for all subsequent requests as a session query parameter

## 📋 2. List Evaluations
**Endpoint:**
https://api.siu.edu.vn/siu_chillout_1/api/v2/client/evaluation/list?session=<sessionId>
type: GET

**Response:**
```json
[
  {
    "id": "evaluation-id-123",
    "name": "My Evaluation",
    "status": "ACTIVE",
    "startTime": 1690000000,
    "endTime": null
  }
]

```
- Look for "status": "ACTIVE" to find the currently running evaluation.

## 📝 3. Submit Answers
**Endpoint:**
https://api.siu.edu.vn/siu_chillout_1/api/v2/submit/<evaluationId>?session=<sessionId>
type: POST
**Request Body (JSON):**
```json
{
  "answerSets": [
    {
      "answers": [
        {
          "mediaItemName": "video_name",
          "start": start_time_in_miliseconds,
          "end": end_time_in_miliseconds
        }
      ]
    }
  ]
}

```
- Start and end times can the same if you want to select a single frame.
- Example:
```json
{
  "answerSets": [
    {
      "answers": [
        {
          "mediaItemName": "L01_V001",
          "start": 1000,
          "end": 1000
        }
      ]
    }
  ]
}
```
**Response:**
```json
{
  "status": true,
  "message": "Submission successful"
}
```
