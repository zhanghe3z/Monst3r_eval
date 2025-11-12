#!/usr/bin/env python3
"""批量处理 ETH3D 数据集（支持多GPU并行）"""

import subprocess
import sys
import os
from pathlib import Path
from multiprocessing import Process
import time

# ==================== 配置区域（方便修改）====================
DATASET_ROOT = "/workspace/eval-benchmark-skeleton/datasets/sampled/eth3d"
OUTPUT_ROOT = "outputs"
DATASET_NAME = "eth3d"  # 输出目录会是 outputs/eth3d/scene_name
WEIGHTS = "checkpoints/MonST3R_PO-TA-S-W_ViTLarge_BaseDecoder_512_dpt.pth"
BATCH_SIZE = 16
NUM_FRAMES = 200
NUM_GPUS = 8  # GPU 数量
# ==========================================================


def find_scenes(dataset_root):
    """查找所有场景的图片路径"""
    scenes = []
    for scene_dir in sorted(Path(dataset_root).iterdir()):
        if not scene_dir.is_dir():
            continue
        
        # 查找 images/custom_undistorted 目录
        img_dir = scene_dir / "images" / "custom_undistorted"
        if img_dir.exists():
            images = list(img_dir.glob("*.JPG")) + list(img_dir.glob("*.jpg"))
            if images:
                scenes.append((scene_dir.name, str(img_dir)))
    return scenes


def run_scene(scene_name, img_path, output_root, dataset_name, gpu_id):
    """处理单个场景"""
    print(f"[GPU {gpu_id}] 处理场景: {scene_name}")
    
    cmd = [
        sys.executable, "demo.py",
        "--input_dir", img_path,
        "--output_dir", f"{output_root}/{dataset_name}",
        "--seq_name", scene_name,
        "--weights", WEIGHTS,
        "--device", "cuda",
        "--batch_size", str(BATCH_SIZE),
        "--num_frames", str(NUM_FRAMES),
    ]
    
    # 设置使用特定的GPU
    env = {"CUDA_VISIBLE_DEVICES": str(gpu_id)}
    
    try:
        subprocess.run(cmd, check=True, cwd="/workspace/monst3r", env={**os.environ, **env})
        print(f"[GPU {gpu_id}] ✓ {scene_name} 完成")
        return True
    except subprocess.CalledProcessError as e:
        print(f"[GPU {gpu_id}] ✗ {scene_name} 失败: {e}")
        return False


def worker_process(scenes, gpu_id, output_root, dataset_name):
    """单个GPU的工作进程"""
    print(f"[GPU {gpu_id}] 启动，分配了 {len(scenes)} 个场景")
    success = 0
    failed = []
    
    for scene_name, img_path in scenes:
        if run_scene(scene_name, img_path, output_root, dataset_name, gpu_id):
            success += 1
        else:
            failed.append(scene_name)
    
    print(f"\n[GPU {gpu_id}] 完成! 成功: {success}/{len(scenes)}")
    if failed:
        print(f"[GPU {gpu_id}] 失败: {', '.join(failed)}")
    
    return success, failed


def main():
    start_time = time.time()
    
    # 查找所有场景
    scenes = find_scenes(DATASET_ROOT)
    print(f"找到 {len(scenes)} 个场景")
    print(f"使用 {NUM_GPUS} 张GPU并行处理")
    
    # 将场景分配给不同的GPU
    scenes_per_gpu = [[] for _ in range(NUM_GPUS)]
    for i, scene in enumerate(scenes):
        gpu_id = i % NUM_GPUS
        scenes_per_gpu[gpu_id].append(scene)
    
    # 打印分配情况
    print(f"\nGPU分配:")
    for gpu_id, gpu_scenes in enumerate(scenes_per_gpu):
        scene_names = [s[0] for s in gpu_scenes]
        print(f"  GPU {gpu_id}: {len(gpu_scenes)} 个场景 - {', '.join(scene_names[:3])}{'...' if len(scene_names) > 3 else ''}")
    
    # 启动多个进程
    print(f"\n{'='*60}")
    print(f"开始并行处理...")
    print(f"{'='*60}\n")
    
    processes = []
    for gpu_id in range(NUM_GPUS):
        if scenes_per_gpu[gpu_id]:  # 只启动有任务的GPU
            p = Process(target=worker_process, args=(scenes_per_gpu[gpu_id], gpu_id, OUTPUT_ROOT, DATASET_NAME))
            p.start()
            processes.append(p)
            time.sleep(0.5)  # 错开启动时间
    
    # 等待所有进程完成
    for p in processes:
        p.join()
    
    # 统计
    elapsed = time.time() - start_time
    print(f"\n{'='*60}")
    print(f"全部完成! 总场景数: {len(scenes)}")
    print(f"总耗时: {elapsed/60:.1f} 分钟")
    print(f"结果保存在: {OUTPUT_ROOT}/{DATASET_NAME}/")
    print(f"{'='*60}")


if __name__ == "__main__":
    # 可选：命令行指定单个场景（单GPU模式）
    if len(sys.argv) > 1:
        scene = sys.argv[1]
        scenes = find_scenes(DATASET_ROOT)
        scenes = [(n, p) for n, p in scenes if n == scene]
        if scenes:
            run_scene(scenes[0][0], scenes[0][1], OUTPUT_ROOT, DATASET_NAME, gpu_id=0)
        else:
            print(f"场景 '{scene}' 不存在")
    else:
        main()

