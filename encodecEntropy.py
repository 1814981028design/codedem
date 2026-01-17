import os
import torch
import soundfile as sf
from encodec_main.encodec.model import EncodecModel
from encodec_main.encodec.utils import convert_audio
from encodec_main.encodec.compress import compress, decompress

device = "cuda" if torch.cuda.is_available() else "cpu"

model = EncodecModel.encodec_model_24khz()
model.set_target_bandwidth(6.0)   # 6 kbps
model = model.to(device)
model.eval()

def analyze_tokens(wav_path):
    """
    初始化、统计 EnCodec 产生的离散 token 数量
    返回：
        n_q
        T_tokens
        total_tokens
        tokens_per_second
    """
    wav_np, sr = sf.read('audio/'+wav_path)

    # 立体声 → mono
    if wav_np.ndim == 2:
        wav_np = wav_np[:, 0]

    duration = len(wav_np) / sr

    # numpy → torch
    wav = torch.from_numpy(wav_np).float().to(device)
    wav = wav.unsqueeze(0)   # [1, T]

    # 官方音频整理（重采样 + 声道）
    wav = convert_audio(
        wav,
        sr,
        model.sample_rate,
        model.channels
    )

    # encode 需要 [1, C, T]
    if wav.dim() == 2:
        wav = wav.unsqueeze(1)   # [1, 1, T]

    with torch.no_grad():
        encoded_frames = model.encode(wav)

    # 拼接所有 frame
    # 每个 frame[0]: [1, n_q, T']
    codes = torch.cat([f[0] for f in encoded_frames], dim=-1)
    codes = codes[0]  # [n_q, T_tokens]

    n_q, T_tokens = codes.shape
    tokens_per_second = (n_q * T_tokens) / duration

    return {
        "duration_sec": duration,
        "n_q": n_q,
        "T_tokens": T_tokens,
        "total_tokens": n_q * T_tokens,
        "tokens_per_second": tokens_per_second
    }


# wav → ecdc（entropy 编码）
def encode_to_ecdc(wav_path):
    """
    xxx.wav → xxx.ecdc
    """
    base, _ = os.path.splitext(wav_path)
    ecdc_path = base + ".ecdc"

    wav_np, sr = sf.read('audio/'+wav_path)

    if wav_np.ndim == 2:
        wav_np = wav_np[:, 0]

    duration = len(wav_np) / sr

    wav = torch.from_numpy(wav_np).float().to(device)
    wav = wav.unsqueeze(0)   # [1, T]

    wav = convert_audio(
        wav,
        sr,
        model.sample_rate,
        model.channels
    )

    # compress 需要 [C, T]
    if wav.dim() == 3:
        wav = wav[0]    # [C, T]

    assert wav.dim() == 2
    assert wav.shape[0] == model.channels

    with torch.no_grad():
        compressed = compress(
            model,
            wav,
            use_lm=True   # 熵编码（LM + arithmetic coding）
        )

    
    with open('text/'+ecdc_path, "wb") as f:
        f.write(compressed)

    file_size = os.path.getsize('text/'+ecdc_path)

    return {
        "ecdc_path": ecdc_path,
        "file_size_bytes": file_size,
        "effective_bitrate_bps": file_size * 8 / duration
    }


# ecdc → wav（官方 entropy 解码）
def decode_from_ecdc(ecdc_path):
    """
    xxx.ecdc → xxx_output.wav
    """
    base, _ = os.path.splitext(ecdc_path)
    output_wav = 'audio/'+base + "_output.wav"

    with open('text/'+ecdc_path, "rb") as f:
        compressed = f.read()

    with torch.no_grad():
        decoded_wav, decoded_sr = decompress(
            compressed,
            device=device
        )

    # [C, T] → [T, C]
    decoded_wav = decoded_wav.cpu().transpose(0, 1).numpy()

    sf.write(
        output_wav,
        decoded_wav,
        decoded_sr,
        subtype="PCM_16"
    )

    return output_wav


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
