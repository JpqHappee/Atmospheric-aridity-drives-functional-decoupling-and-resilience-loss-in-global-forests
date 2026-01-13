import os
import numpy as np
import statsmodels.api as sm
import rasterio
from rasterio.windows import Window
from tqdm import tqdm
import re
from datetime import datetime
from dateutil.relativedelta import relativedelta

# 忽略0不能做被除数的情况
np.seterr(divide='ignore', invalid='ignore')

# 输入参数设置
input_tif_folder = "I:/GPP and resilience/WUE_GPP/orgin_GPPflux/STL/residual/"
output_folder = "I:/GPP and resilience/WUE_GPP/orgin_GPPflux/STL/residual/AR/"
window_size = 60  # 滑动窗口大小(60个月)
step = 1  # 滑动步长(1表示逐月滑动)

# 创建输出文件夹
os.makedirs(output_folder, exist_ok=True)

# 获取所有TIF文件并按时间排序
tif_files = sorted([f for f in os.listdir(input_tif_folder) if f.endswith('.tif')])
num_files = len(tif_files)

if num_files < window_size:
    raise ValueError(f"时间序列长度({num_files})小于窗口大小({window_size})")


# 从文件名中提取时间信息
def extract_date_from_filename(filename):
    # 假设文件名中包含日期信息，如"200501.tif"或"GPP_200501_residual.tif"
    match = re.search(r'(\d{6})', filename)
    if match:
        return match.group(1)
    else:
        raise ValueError(f"无法从文件名 {filename} 中提取日期信息")


# 获取第一个文件的日期作为基准
base_date_str = extract_date_from_filename(tif_files[0])
base_date = datetime.strptime(base_date_str, "%Y%m")

# 读取第一个文件获取元数据
with rasterio.open(os.path.join(input_tif_folder, tif_files[0])) as src:
    meta = src.meta
    height, width = src.height, src.width

# 更新元数据以匹配计算结果
meta.update(dtype=rasterio.float32, count=1, nodata=np.nan)

# 计算总窗口数量
num_windows = num_files - window_size + 1


# 处理函数
def process_pixel_time_series(time_series_window):
    """处理单个像素的时间序列窗口"""
    valid_data = time_series_window[~np.isnan(time_series_window)]

    if len(valid_data) > 1 and (valid_data != 0).any():
        # 计算一阶自相关系数
        autocorr = sm.tsa.acf(valid_data, fft=False, nlags=1)[1]

        # 计算残差(使用差分计算)
        residual = np.diff(valid_data)
        residual_mean = residual.mean() if len(residual) > 0 else np.nan
    else:
        autocorr = np.nan
        residual_mean = np.nan

    return autocorr, residual_mean


# 分块处理函数
def process_in_chunks():
    """分块处理大影像"""
    chunk_size = 256  # 分块大小

    # 为每个窗口创建输出文件
    for win_idx in range(num_windows):
        # 计算当前窗口的结束日期（精确月份计算）
        end_date = base_date + relativedelta(months=+(win_idx + window_size - 1))
        date_suffix = end_date.strftime("%Y%m")

        autocorr_output = os.path.join(output_folder, f"autocorrelation_{date_suffix}.tif")
        residual_output = os.path.join(output_folder, f"residual_{date_suffix}.tif")

        with rasterio.open(autocorr_output, 'w', **meta) as autocorr_dst, \
                rasterio.open(residual_output, 'w', **meta) as residual_dst:

            for i in tqdm(range(0, height, chunk_size), desc=f"处理窗口 {win_idx + 1}/{num_windows} ({date_suffix})"):
                for j in range(0, width, chunk_size):
                    # 确定当前块的大小
                    win_height = min(chunk_size, height - i)
                    win_width = min(chunk_size, width - j)
                    window = Window(j, i, win_width, win_height)

                    # 初始化结果数组
                    autocorr_results = np.full((win_height, win_width), np.nan, dtype=np.float32)
                    residual_results = np.full((win_height, win_width), np.nan, dtype=np.float32)

                    # 读取当前窗口的时间序列数据
                    time_series_data = []
                    for tif_file in tif_files[win_idx:win_idx + window_size]:
                        with rasterio.open(os.path.join(input_tif_folder, tif_file)) as src:
                            data = src.read(1, window=window)
                        time_series_data.append(data)

                    time_series_stack = np.stack(time_series_data, axis=-1)  # (h, w, t)

                    # 处理每个像素
                    for x in range(win_height):
                        for y in range(win_width):
                            pixel_series = time_series_stack[x, y, :]
                            autocorr, residual = process_pixel_time_series(pixel_series)
                            autocorr_results[x, y] = autocorr
                            residual_results[x, y] = residual

                    # 写入结果
                    autocorr_dst.write(autocorr_results, 1, window=window)
                    residual_dst.write(residual_results, 1, window=window)


# 执行处理
process_in_chunks()

print(f"处理完成!共生成 {num_windows} 个窗口的结果")