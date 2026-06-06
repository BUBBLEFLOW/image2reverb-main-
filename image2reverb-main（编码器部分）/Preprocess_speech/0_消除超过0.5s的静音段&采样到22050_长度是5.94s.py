import os
import glob
import librosa
import soundfile as sf
import numpy as np

# 输入和输出目录
input_dir = "/home/cxw/image2IR/image2reverb-main/datasets/clean"
output_dir = "/home/cxw/image2IR/image2reverb-main/datasets/cleanspeech"

# 确保输出目录存在
os.makedirs(output_dir, exist_ok=True)

# 目标采样率和片段长度(秒)
target_sr = 22050
segment_length = 5.94  # 秒
segment_samples = int(segment_length * target_sr)  # 转换为样本数

# 静音检测参数
silence_threshold = 0.01  # 能量阈值，可根据需要调整


def is_silent(audio, threshold=silence_threshold):
    """判断音频是否为静音段"""
    # 计算音频的均方根能量
    rms = np.sqrt(np.mean(audio ** 2))
    return rms < threshold


# 获取所有WAV文件
wav_files = glob.glob(os.path.join(input_dir, "*.wav"))
print(f"找到 {len(wav_files)} 个WAV文件")

# 处理每个WAV文件
for file_idx, file_path in enumerate(wav_files, 1):
    try:
        # 获取文件名（不含路径和扩展名）
        file_name = os.path.splitext(os.path.basename(file_path))[0]
        print(f"处理文件 {file_idx}/{len(wav_files)}: {file_name}")

        # 加载音频并转换采样率
        audio, sr = librosa.load(file_path, sr=target_sr)

        # 计算可以切分的片段数量
        num_segments = len(audio) // segment_samples

        # 切分音频并处理每个片段
        for seg_idx in range(num_segments):
            start = seg_idx * segment_samples
            end = start + segment_samples
            segment = audio[start:end]

            # 检查是否为静音段
            if not is_silent(segment):
                # 构建输出文件名
                output_file = f"{file_name}_seg{seg_idx}.wav"
                output_path = os.path.join(output_dir, output_file)

                # 保存音频片段
                sf.write(output_path, segment, target_sr)
                print(f"保存非静音片段: {output_file}")

    except Exception as e:
        print(f"处理文件 {file_path} 时出错: {str(e)}")

print("处理完成！")
