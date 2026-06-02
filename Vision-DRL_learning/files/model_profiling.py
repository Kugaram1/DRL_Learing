import torch
from thop import profile
from stable_baselines3 import PPO

# 1. Load the model onto your RTX 3050 (cuda)
model_path = "vision_drl_cartpole_stacked_final.zip" 
trained_model = PPO.load(model_path, device="cuda")

# 2. Extract the trained CNN from the loaded model
cnn_extractor = trained_model.policy.features_extractor

# 3. Generate dummy data AND move it to the GPU
# The .to("cuda") command pushes these 12 channels of static directly to the RTX 3050
dummy_image_stack = torch.randn(1, 12, 84, 84).to("cuda")

# 4. Run the Profiler (Both data and weights are now on the GPU!)
macs, params = profile(cnn_extractor, inputs=(dummy_image_stack, ))

# 5. Calculate GFLOPS
flops_per_pass = macs * 2
target_hz = 50 
required_gflops = (flops_per_pass * target_hz) / 1e9

print("\n" + "="*45)
print(" RTX 3050 VISUAL CARTPOLE COMPUTE PROFILE")
print("="*45)
print(f"Total Model Parameters: {params:,}")
print(f"Mathematical Operations: {flops_per_pass:,} per frame")
print(f"Required GFLOPS at {target_hz}Hz: {required_gflops:.5f} GFLOPS")
print("="*45)
