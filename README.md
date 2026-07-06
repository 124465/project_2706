RUGD + BLIP2 + Stable Diffusion img2img + PyTorch

当前项目重点：
- 保留 `RUGD` 的场景结构，服务于面向导航的实验设计
- 按场景划分 `train/val`，避免随机混合连续帧
- 将 `VLM` 输出保存为结构化元数据，便于后续融合
- 先建立语义分割基线，再逐步接入导航决策逻辑
- 将分割标签进一步转换为可通行性、风险等级和代价图
- 在无实体机器人的前提下输出离线路径与动作建议

`scripts/prepare_rugd.py` 使用的原始数据集路径：
- `D:/PythonProject/project_2607/RUGD/RUGD_frames-with-annotations`
- `D:/PythonProject/project_2607/RUGD/RUGD_annotations`

推荐执行顺序：

```bash
python scripts/prepare_rugd.py
python scripts/split_dataset.py
python scripts/generate_caption.py
python scripts/generate_augmented.py
python scripts/train.py
python scripts/evaluate.py
python scripts/build_navigation_labels.py
python scripts/plan_local_path.py --cost-map data/RUGD/navigation/cost/<scene>/<frame>.png
python scripts/predict_and_plan.py --image data/RUGD/images/<scene>/<frame>.png
python scripts/evaluate_path.py --result-json outputs/predict_and_plan/<frame>/result.json
```

生成的数据与文件：
- `data/RUGD/images/<scene>/<frame>.png`
- `data/RUGD/masks/<scene>/<frame>.png`
- `data/RUGD/metadata/samples.txt`
- `data/RUGD/metadata/scenes.txt`
- `data/RUGD/metadata/captions.jsonl`
- `data/RUGD/train.txt`
- `data/RUGD/val.txt`
- `data/RUGD/navigation/nav_class/<scene>/<frame>.png`
- `data/RUGD/navigation/risk_level/<scene>/<frame>.png`
- `data/RUGD/navigation/cost/<scene>/<frame>.png`
- `data/RUGD/navigation/traversable/<scene>/<frame>.png`

说明：
- `train.txt` 和 `val.txt` 中保存的是相对路径，例如 `scene_01/000123.png`
- `scripts/train.py` 现在已经提供了基于 `torchvision` 的语义分割基线
- `scripts/evaluate.py` 默认会在 `val.txt` 上评估保存好的模型
- `configs/navigation_label_map.json` 用来控制原始标签到导航语义的映射关系
- 当前已经提供了一版偏保守的初始导航代价配置，适合先做离线路径规划原型
- 如果你的目标机器人类型、轮胎特性或风险偏好不同，可以继续调整各类别的 `nav_class`、`risk_level` 和 `cost`

基线训练：

```bash
python scripts/train.py --model lraspp --epochs 20 --batch-size 4
```

可选模型：

```bash
python scripts/train.py --model deeplabv3 --epochs 20 --batch-size 4
```

模型评估：

```bash
python scripts/evaluate.py --checkpoint outputs/segmentation_baseline/best_model.pt
```

根据真值 mask 构建导航标签：

```bash
python scripts/build_navigation_labels.py --split data/RUGD/train.txt
```

训练输出：
- `outputs/segmentation_baseline/best_model.pt`
- `outputs/segmentation_baseline/last_model.pt`
- `outputs/segmentation_baseline/train_metrics.json`

导航输出：
- `data/RUGD/navigation/navigation_build_summary.json`
- `outputs/local_planner/<frame>_path.png`
- `outputs/local_planner/<frame>_path.json`
- `outputs/predict_and_plan/<frame>/result.json`
- `outputs/predict_and_plan/<frame>/path_overlay.png`

导航评估：
- 如果 `configs/navigation_label_map.json` 存在，`scripts/evaluate.py` 还会额外输出
  `traversability_acc` 和 `traversability_iou`

局部路径规划：

```bash
python scripts/plan_local_path.py ^
  --cost-map data/RUGD/navigation/cost/<scene>/<frame>.png ^
  --image data/RUGD/images/<scene>/<frame>.png
```

路径规划脚本输出：
- 一张叠加了路径、起点、终点和动作建议的可视化图片
- 一个 JSON 文件，包含路径点序列、起点、终点、路径代价和离散动作建议

当前动作空间：
- `forward`
- `turn_left`
- `turn_right`
- `stop`

从模型预测结果自动生成路径：

```bash
python scripts/predict_and_plan.py ^
  --image data/RUGD/images/<scene>/<frame>.png ^
  --checkpoint outputs/segmentation_baseline/best_model.pt
```

该脚本会自动完成：
- 单张图像语义分割预测
- 原始标签到导航语义映射
- 代价图生成
- 局部路径规划
- 动作建议输出
- 可视化结果保存

可选：引入高层规划（子目标序列）。

```bash
python scripts/predict_and_plan.py ^
  --image data/RUGD/images/<scene>/<frame>.png ^
  --checkpoint outputs/segmentation_baseline/best_model.pt ^
  --high-level-backend heuristic ^
  --high-level-goal "向前寻找低代价通路" ^
  --high-level-max-subgoals 3
```

高层规划参数说明：
- `--high-level-backend`：`none`/`heuristic`/`api`/`local`
- `--planner-api-url`、`--planner-api-key`：当 backend 为 `api` 时使用
- `--planner-model`：当 backend 为 `api` 或 `local` 时指定模型名/路径

输出内容：
- `pred_raw_labels.png`
- `pred_raw_labels_color.png`
- `nav_class.png`
- `risk_level.png`
- `cost.png`
- `traversable.png`
- `path_overlay.png`
- `result.json`

路径质量评估：

```bash
python scripts/evaluate_path.py ^
  --result-json outputs/predict_and_plan/<frame>/result.json
```

路径评估输出指标包括：
- `is_collision_free`
- `path_length_px`
- `path_cost_sum`
- `path_cost_mean`
- `path_cost_max`
- `collision_count`
- `collision_ratio`
- `heading_change_mean_deg`
- `heading_change_max_deg`
