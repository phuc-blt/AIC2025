import json

# Input file
input_path = "/workspace/competitions/AIC_2025/SIU_ChillOut/Swcyen/Random_bullshit_that_i_have_to_do/fps.json"
output_path = "/workspace/competitions/AIC_2025/SIU_ChillOut/Swcyen/Random_bullshit_that_i_have_to_do/fps_correct.json"

with open(input_path, "r") as f:
    text = f.read().strip()

# Ensure it's wrapped as a list
if not text.startswith("["):
    text = "[" + text.rstrip(",") + "]"

data = json.loads(text)

fpses = {item["video_path"]: item["fps"] for item in data}

with open(output_path, "w") as f:
    json.dump(fpses, f, indent=4)

print(f"✅ Fixed and saved to {output_path}")
