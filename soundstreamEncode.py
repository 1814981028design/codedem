import os
import torch
import soundfile as sf
from torch import nn
from SoundStream_main.net import SoundStream  # 引入 SoundStream 模型
# 维度不对
device = "cuda" if torch.cuda.is_available() else "cpu"

soundstream = SoundStream(C=1, D=1, n_q=1, codebook_size=1).to(device)
soundstream.eval()  # 设置为评估模式

def encode_to_tokens(wav_path):
    """
    编码 WAV 文件为 tokens 文件并保存
    """
    base, _ = os.path.splitext(wav_path)
    token_path = base + ".tokens"

    # 读取 WAV 文件
    wav_np, sr = sf.read('audio/' + wav_path)
    # print(wav_np.shape,sr)
    # 如果是立体声，转换为单声道
    if wav_np.ndim == 2:
        wav_np = wav_np[:, 0]

    duration = len(wav_np) / sr

    # 转换为 torch tensor
    wav = torch.from_numpy(wav_np).float().to(device)
    # print(wav.shape)

    wav=wav.view(1, 1, -1) 
    # 使用 SoundStream 编码音频
    with torch.no_grad():
        encoded_output = soundstream(wav)  # 维度不对，使用 forward 方法进行编码

    # 获取编码结果
    codes = encoded_output

    # 保存编码后的 tokens
    with open('text/' + token_path, "wb") as f:
        f.write(codes.cpu().numpy().tobytes())

    file_size = os.path.getsize('text/' + token_path)

    return {
        "token_path": token_path,
        "file_size_bytes": file_size,
        "effective_bitrate_bps": file_size * 8 / duration
    }

# 解码 tokens 文件为 WAV 文件
def decode_from_tokens(token_path):
    """
    解码 tokens 文件为 WAV 文件
    """
    base, _ = os.path.splitext(token_path)
    output_wav = 'audio/' + base + "_output.wav"

    # 读取编码后的 token 文件
    with open('text/' + token_path, "rb") as f:
        encoded = f.read()

    # 将 encoded tokens 转换为 torch tensor
    encoded_tensor = torch.tensor(list(encoded)).float().to(device)
    encoded_tensor = encoded_tensor.unsqueeze(0)  # [1, T_tokens]

    # 使用 decoder 进行解码
    with torch.no_grad():
        decoded_wav = soundstream.decoder(encoded_tensor)  # 使用 decoder 进行解码

    # 转置并转换为 numpy 数组
    decoded_wav = decoded_wav.cpu().transpose(0, 1).numpy()

    # 保存解码后的 WAV 文件
    sf.write(
        output_wav,
        decoded_wav,
        soundstream.sample_rate,
        subtype="PCM_16"
    )

    return output_wav


if __name__ == "__main__":
    # 指定要编码的 WAV 文件
    wav_path = "000057.wav"

    # 编码 WAV 文件为 token
    enc_info = encode_to_tokens(wav_path)
    print("编码完成：")
    print(enc_info)

    # 解码 token 文件为 WAV 文件
    out_wav = decode_from_tokens(enc_info["token_path"])
    print(f"解码完成：保存为 {out_wav}")
