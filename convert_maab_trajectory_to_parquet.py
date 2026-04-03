#!/usr/bin/env python3
"""
将 MAAB trajectory-test CSV 文件转换为 Parquet 格式

MAAB trajectory 文件结构与 ReasoningBank 完全相同，支持快速计算 P/R 指标
"""

import os
import sys
import argparse
import pandas as pd
import time
from pathlib import Path
from datetime import datetime

def convert_trajectory_csv_to_parquet(
    csv_file: Path,
    output_dir: Path = None,
    compress: str = 'snappy',
) -> dict:
    """将单个 trajectory-test CSV 文件转换为 Parquet 格式"""
    result = {
        'input_file': str(csv_file),
        'output_file': None,
        'csv_size_mb': 0.0,
        'parquet_size_mb': 0.0,
        'compression_ratio': 0.0,
        'num_rows': 0,
        'convert_time': 0.0,
        'status': 'error',
        'error_msg': None,
    }

    if not csv_file.exists():
        result['error_msg'] = f"文件不存在: {csv_file}"
        return result

    if output_dir is None:
        output_dir = csv_file.parent

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    parquet_file = output_dir / (csv_file.stem + '.parquet')

    try:
        print(f"  📖 读取 CSV: {csv_file.name}")
        start_read = time.time()
        df = pd.read_csv(csv_file)
        read_time = time.time() - start_read

        num_rows = len(df)
        print(f"     ✓ {num_rows:,} 行，耗时 {read_time:.2f}s")

        print(f"  💾 写入 Parquet: {parquet_file.name}")
        start_write = time.time()
        df.to_parquet(parquet_file, compression=compress, index=False)
        write_time = time.time() - start_write

        csv_size = csv_file.stat().st_size / (1024 * 1024)
        parquet_size = parquet_file.stat().st_size / (1024 * 1024)
        compression_ratio = (1 - parquet_size / csv_size) * 100 if csv_size > 0 else 0

        total_time = read_time + write_time

        print(f"     ✓ {parquet_size:.2f} MB，耗时 {write_time:.2f}s")
        print(f"  📊 压缩率: {csv_size:.2f} MB → {parquet_size:.2f} MB ({compression_ratio:.1f}% 压缩)")

        result.update({
            'output_file': str(parquet_file),
            'csv_size_mb': csv_size,
            'parquet_size_mb': parquet_size,
            'compression_ratio': compression_ratio,
            'num_rows': num_rows,
            'convert_time': total_time,
            'status': 'success',
            'error_msg': None,
        })

    except Exception as e:
        result['error_msg'] = str(e)
        print(f"  ❌ 转换失败: {e}")

    return result


def parse_period_range(period_str: str):
    """解析 period 范围"""
    if '-' in period_str:
        start, end = map(int, period_str.split('-'))
        return list(range(start, end + 1))
    else:
        return [int(period_str)]


def main():
    parser = argparse.ArgumentParser(
        description="将 MAAB trajectory-test CSV 文件批量转换为 Parquet 格式",
    )

    parser.add_argument(
        '--periods',
        type=str,
        default='50-59',
        help='Period 范围或单个 period（默认: 50-59）',
    )

    parser.add_argument(
        '--results-dir',
        type=str,
        default='/home/yuanhx/storage/second/maab/results',
        help='结果目录',
    )

    parser.add_argument(
        '--compress',
        type=str,
        default='snappy',
        choices=['snappy', 'gzip', 'brotli', None],
        help='压缩算法（默认: snappy）',
    )

    args = parser.parse_args()

    periods = parse_period_range(args.periods)
    results_dir = Path(args.results_dir)

    print("=" * 80)
    print("🔄 MAAB Trajectory-Test CSV → Parquet 批量转换")
    print("=" * 80)
    print(f"\nPeriods: {periods}")
    print(f"结果目录: {results_dir}")
    print(f"压缩算法: {args.compress}")
    print(f"开始时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")

    all_results = []
    total_csv_size = 0.0
    total_parquet_size = 0.0
    total_time = 0.0
    success_count = 0

    for period in periods:
        csv_file = results_dir / f"period-{period}-trajectory-test.csv"
        print(f"Period {period}:")

        result = convert_trajectory_csv_to_parquet(csv_file, results_dir, args.compress)
        all_results.append(result)

        if result['status'] == 'success':
            success_count += 1
            total_csv_size += result['csv_size_mb']
            total_parquet_size += result['parquet_size_mb']
            total_time += result['convert_time']
        else:
            print(f"  ⚠️  {result['error_msg']}")

    print("\n" + "=" * 80)
    print("转换完成")
    print("=" * 80)

    print(f"\n✅ 成功: {success_count}/{len(periods)} periods")

    if success_count > 0:
        overall_compression = (1 - total_parquet_size / total_csv_size) * 100 if total_csv_size > 0 else 0
        print(f"\n📊 总体统计:")
        print(f"  CSV 总大小:       {total_csv_size:.2f} MB")
        print(f"  Parquet 总大小:   {total_parquet_size:.2f} MB")
        print(f"  总压缩率:         {overall_compression:.1f}%")
        print(f"  转换耗时:         {total_time:.1f} 秒")

    print(f"\n⏰ 完成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

    return all_results


if __name__ == '__main__':
    results = main()
