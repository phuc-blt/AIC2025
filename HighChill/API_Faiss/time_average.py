import os
import json
from datetime import datetime

# Đường dẫn gốc
base_dir = "/workspace/competitions/AIC_2025/SIU_ChillOut/HighChill/API_Response_Logs"

# List lưu records
records = []

# Lấy tất cả file kết thúc bằng "_response_time.json"
for filename in os.listdir(base_dir):
    if not filename.endswith("_response_time.json"):
        continue
    
    model = filename.replace("_response_time.json", "")
    file_path = os.path.join(base_dir, filename)
    
    with open(file_path, "r") as f:
        data = json.load(f)
    
    total_responses = len(data.get("records", []))
    
    if model == "Combine":
        temporal_times = []
        rrf_times = []
        temporal_count = 0
        rrf_count = 0
        
        for record in data.get("records", []):
            rt = record.get("response_time")
            req_type = record.get("request_type")
            
            if req_type == "temporal":
                temporal_times.append(rt)
                temporal_count += 1
            elif req_type == "rrf":
                rrf_times.append(rt)
                rrf_count += 1
        
        if temporal_times:
            records.append({
                "model": "Combine",
                "request_type": "temporal",
                "total_responses": temporal_count,
                "time_average": round(sum(temporal_times) / len(temporal_times), 4)
            })
        
        if rrf_times:
            records.append({
                "model": "Combine",
                "request_type": "rrf",
                "total_responses": rrf_count,
                "time_average": round(sum(rrf_times) / len(rrf_times), 4)
            })
    
    else:
        times = [record.get("response_time") for record in data.get("records", []) if "response_time" in record]
        
        if times:
            records.append({
                "model": model,
                "total_responses": total_responses,
                "time_average": round(sum(times) / len(times), 4)
            })

# Tạo dict kết quả
result = {
    "last_updated": datetime.now().strftime("%Y-%m-%dT%H:%M:%S"),
    "records": records
}

# Lưu kết quả
output_path = os.path.join(base_dir, "average_response_time.json")
with open(output_path, "w") as f:
    json.dump(result, f, indent=2)

print(f"Đã cập nhật {output_path} lúc {result['last_updated']}")
