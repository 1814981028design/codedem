import os
import torch
import soundfile as sf
import numpy as np
from encodec_main.encodec.model import EncodecModel
from encodec_main.encodec.utils import convert_audio

model = EncodecModel.encodec_model_24khz()
model.set_target_bandwidth(3.0)
model.eval()

input_wav = "000057.wav"
wav, sr = sf.read('audio/'+input_wav)

if wav.ndim == 2:
    wav = wav[:, 0]

wav = torch.from_numpy(wav).float().unsqueeze(0)
duration = wav.shape[-1] / sr
print(f"Input duration: {duration:.2f} seconds")

wav = convert_audio(wav, sr, model.sample_rate, model.channels)

with torch.no_grad():
    encoded_frames = model.encode(wav.unsqueeze(0))

print(encoded_frames[0][0].shape,encoded_frames[0][0].max())

codes = encoded_frames[0][0][0].cpu().numpy()  # [8, T]

n_q, T = codes.shape
tokens_per_second = n_q * T / duration

print("codes shape:", codes.shape)
print("int tokens per second:", tokens_per_second)

# 保存为 raw binary（可逆、紧凑）
codes_uint16 = codes.astype(np.uint16)

base_name, _ = os.path.splitext(input_wav)
bin_path = 'text/'+base_name + ".bin"
codes_uint16.tofile(bin_path)

file_size = os.path.getsize(bin_path)
print(f"{bin_path} saved")
print(f"file size: {file_size} bytes")
print(f"effective bitrate: {file_size * 8 / duration:.2f} bps")

# ===== 从 bin 还原并解码 =====
loaded = np.fromfile(bin_path, dtype=np.uint16)
loaded = loaded.reshape(n_q, T)
loaded = torch.from_numpy(loaded).long()

reconstructed_frames = [(loaded.unsqueeze(0), None)]

with torch.no_grad():
    decoded = model.decode(reconstructed_frames)

out = decoded.squeeze(0).transpose(0, 1).cpu().numpy()

output_wav = 'audio/'+base_name + "_output.wav"
sf.write(output_wav, out, model.sample_rate, subtype="PCM_16")

print(f"{output_wav} saved")
