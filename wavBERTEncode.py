import os
import torch
import soundfile as sf
from transformers import Wav2Vec2Processor, Wav2Vec2ForCTC
import numpy as np

device = "cuda" if torch.cuda.is_available() else "cpu"

# 加载 Wav2Vec2 预训练模型 (模型没微调，效果不对)
processor = Wav2Vec2Processor.from_pretrained("facebook/wav2vec2-large-960h")
model = Wav2Vec2ForCTC.from_pretrained("facebook/wav2vec2-large-960h")
model = model.to(device)
model.eval()

def analyze_tokens(wav_path):
    """
    初始化、统计 Wav2Vec2 产生的离散 token 数量
    返回：
        n_q
        T_tokens
        total_tokens
        tokens_per_second
    """
    wav_np, sr = sf.read('audio/' + wav_path)

    # 立体声 → mono
    if wav_np.ndim == 2:
        wav_np = wav_np[:, 0]

    duration = len(wav_np) / sr

    # numpy → torch
    wav = torch.from_numpy(wav_np).float().to(device)
    wav = wav.unsqueeze(0)   # [1, T]

    # Wav2Vec2 需要进行预处理
    input_values = processor(wav_np, return_tensors="pt").input_values.to(device)

    # 使用模型进行编码
    with torch.no_grad():
        logits = model(input_values).logits

    # 使用 argmax 获取最大概率的token
    predicted_ids = torch.argmax(logits, dim=-1)
    n_q, T_tokens = predicted_ids.shape

    tokens_per_second = (n_q * T_tokens) / duration

    return {
        "duration_sec": duration,
        "n_q": n_q,
        "T_tokens": T_tokens,
        "total_tokens": n_q * T_tokens,
        "tokens_per_second": tokens_per_second
    }


def encode_to_ecdc(wav_path):
    """
    xxx.wav → xxx.ecdc
    """
    base, _ = os.path.splitext(wav_path)
    ecdc_path = base + ".ecdc"

    wav_np, sr = sf.read('audio/' + wav_path)

    if wav_np.ndim == 2:
        wav_np = wav_np[:, 0]

    duration = len(wav_np) / sr

    wav = torch.from_numpy(wav_np).float().to(device)
    wav = wav.unsqueeze(0)   # [1, T]

    # Wav2Vec2 需要进行预处理
    input_values = processor(wav_np, return_tensors="pt").input_values.to(device)

    # 使用模型进行编码
    with torch.no_grad():
        logits = model(input_values).logits

    # 使用 argmax 获取最大概率的token
    predicted_ids = torch.argmax(logits, dim=-1)
    compressed = predicted_ids.squeeze(0).cpu().numpy()

    # 将生成的 token 保存为文件
    with open('text/' + ecdc_path, "wb") as f:
        f.write(compressed.tobytes())

    file_size = os.path.getsize('text/' + ecdc_path)

    return {
        "ecdc_path": ecdc_path,
        "file_size_bytes": file_size,
        "effective_bitrate_bps": file_size * 8 / duration
    }


def decode_from_ecdc(ecdc_path):
    """
    xxx.ecdc → xxx_output.wav
    """
    base, _ = os.path.splitext(ecdc_path)
    output_wav = 'audio/' + base + "_output.wav"

    with open('text/' + ecdc_path, "rb") as f:
        compressed = np.frombuffer(f.read(), dtype=np.int32)

    # 假设你有一个解码器将 token 转换回音频
    # 这里没有现成的解码模型，因此我们需要进行一些模拟处理
    # 此处我们将解码过程作为示例，通常你会使用语音合成模型来恢复音频
    # 这里为了模拟恢复过程，假设我们用预先训练的模型解码
    reconstructed_audio = simulate_decoder(compressed)

    # 将解码后的音频保存为文件
    sf.write(output_wav, reconstructed_audio, 16000, subtype="PCM_16")

    return output_wav


def simulate_decoder(tokens):
    """
    模拟解码过程，将 token 转回音频
    由于 Wav2Vec2 本身并不支持解码，这里是一个假设的解码步骤
    实际应用中，您可以使用其他语音合成模型（如 Tacotron 或 WaveGlow）
    """
    # 这里的解码过程将会非常简化，只是为了保持代码的完整性
    # 通常应该用更复杂的解码器来生成真实的音频
    reconstructed_audio = np.random.randn(len(tokens))  # 随机生成一些数据
    return reconstructed_audio


if __name__ == "__main__":
    wav_path = "000057.wav"

    stats = analyze_tokens(wav_path)
    print("===== TOKEN STAT =====")
    for k, v in stats.items():
        print(f"{k}: {v}")
    print("======================")

    enc_info = encode_to_ecdc(wav_path)
    print(enc_info)

    out_wav = decode_from_ecdc(enc_info["ecdc_path"])
    print("decoded wav:", out_wav)
