import os
import random
import numpy as np
import librosa
import soundfile as sf
from tqdm import tqdm

# 定义目录路径
rir_dir = "/home/cxw/image2IR/image2reverb-main/datasets/image2reverb/train_B"
speech_dir = "/home/cxw/image2IR/image2reverb-main/datasets/cleanspeech"
output_dir = "/home/cxw/image2IR/image2reverb-main/datasets/image2reverb/train_C"

# 确保输出目录存在
os.makedirs(output_dir, exist_ok=True)

# 目标采样率和时长
target_sr = 22050
target_duration = 5.94  # 秒
target_length = int(target_sr * target_duration)

# 获取所有RIR文件
rir_files = [f for f in os.listdir(rir_dir) if f.endswith(('.wav', '.flac', '.mp3'))]
print(f"找到 {len(rir_files)} 个RIR文件")

# 获取所有语音文件
speech_files = [f for f in os.listdir(speech_dir) if f.endswith(('.wav', '.flac', '.mp3'))]
print(f"找到 {len(speech_files)} 个语音文件")

if not speech_files:
    raise ValueError("在语音目录中未找到任何音频文件")

# 处理每个RIR文件
for rir_file in tqdm(rir_files, desc="处理进度"):
    try:
        # 随机选择一个语音文件
        speech_file = random.choice(speech_files)

        # 加载RIR音频
        rir_path = os.path.join(rir_dir, rir_file)
        rir, rir_sr = librosa.load(rir_path, sr=target_sr)

        # 加载语音音频
        speech_path = os.path.join(speech_dir, speech_file)
        speech, speech_sr = librosa.load(speech_path, sr=target_sr)

        # 音频卷积
        convolved = np.convolve(speech, rir, mode='full')

        # 标准化处理
        convolved = convolved / np.max(np.abs(convolved))

        # 调整长度到目标时长
        if len(convolved) > target_length:
            # 如果太长，截断
            result = convolved[:target_length]
        else:
            # 如果太短，补零
            result = np.pad(convolved, (0, target_length - len(convolved)), mode='constant')

        # 保存结果
        output_path = os.path.join(output_dir, rir_file)
        sf.write(output_path, result, target_sr)

    except Exception as e:
        print(f"处理文件 {rir_file} 时出错: {str(e)}")

print("处理完成！")
