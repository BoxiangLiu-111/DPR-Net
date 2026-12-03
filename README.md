# DPR-Net

DPR-Net restores underwater-to-air images in two stages. NAFNet produces a full-resolution RGB image. A convolutional network then uses a 512 × 384 copy of that image to predict an eight-knot monotonic luminance curve. The same curve adjusts luminance across the full-resolution image, and the original color residual is added back. See the [curve predictor](01_indoor_experiments/DPR-Net/scripts/project/photometric/model.py) and [full-resolution mapping](01_indoor_experiments/DPR-Net/scripts/project/photometric/curve.py).

## Choose a starting point

| Goal | Start here | What you need |
| --- | --- | --- |
| Recompute the indoor comparison (Table 1) | [Evaluation configuration](04_evaluation/table1_existing_outputs.json) | Restored PNGs for each method and matching ground truth |
| Train or test DPR-Net | [DPR-Net project](01_indoor_experiments/DPR-Net/scripts/project) | Paired NAFNet outputs and ground truth for training, or a trained DPR-Net checkpoint for testing |
| Inspect the outdoor experiment | [Outdoor inference plan](02_outdoor_generalization/inference_and_evaluation/paper_plan.json) | Two scenes, 24 paired images and model checkpoints. See the implementation notes below |
| Reproduce the ablations (Table 3) | [Ablation studies](03_ablation_studies) | NAFNet outputs and paired ground truth. Both ablation checkpoints are included |
| Measure parameters and inference time | [Benchmark configuration](05_complexity_benchmark/config.json) | Model sources, weights, test inputs and a CUDA device |
| Recreate the luminance-bin analysis (Figure 3) | [Analysis script](06_luminance_bins/compute_multiscene_mae.py) | Restored images, ground truth and the source-image inventory referenced by the script |

The repository ships the indoor [240-image test manifest](07_test_manifest/test_images_240.csv) and the Learnable Gamma and Direct RGB Mapping checkpoints. Supply the image datasets and the five main-method checkpoints separately. The configuration files contain example filesystem paths. Replace them with paths on your machine before running an experiment.

## Recompute Table 1 from restored images

This is the shortest route if you already have predictions. The evaluator reads one PNG per image ID from each method directory and pairs it with the same filename in the ground-truth directory.

1. Set up PyTorch and torchvision for your device. The original DPR-Net environment records Python 3.10.8, PyTorch 2.1.2+cu121 and torchvision 0.16.2+cu121. See the [environment snapshot](01_indoor_experiments/DPR-Net/scripts/project/environment/conda-environment.yml). The evaluator also uses NumPy, OpenCV, scikit-image, LPIPS and openpyxl.
2. Edit [table1_existing_outputs.json](04_evaluation/table1_existing_outputs.json). Set `gt_dir`, point each entry in `methods` to its restored PNG directory, and choose an empty or new `output_dir`. The evaluator defaults to `cuda:0`. Set `"device": "cpu"` for CPU evaluation.
3. From the repository root, run the command below.

```shell
python 04_evaluation/evaluate_paper.py --config 04_evaluation/table1_existing_outputs.json
```

The output contains `per_image.csv`, `per_scene.csv` and `table_mean_sd.csv`. The 240 pairs span S03 (55), S14 (81), S17 (63), S20 (19) and S21 (22). Each scene contributes equally to the reported mean. The standard deviation is the sample standard deviation of the five scene means.

| Experiment | Higher is better | Lower is better |
| --- | --- | --- |
| Indoor and outdoor comparisons | PSNR, SSIM | LPIPS-Alex, CIEDE2000, AMBE-GT, MAE-Y |
| Ablation study | PSNR, SSIM | CIEDE2000, MAE-Y, WD-Y |

MAE-Y and WD-Y are saved on a 0–1 scale. For table columns labeled in units of 10⁻³, multiply both the mean and standard deviation by 1,000.

## Train and test DPR-Net

Start in the [DPR-Net project directory](01_indoor_experiments/DPR-Net/scripts/project). Install the model dependencies listed in its environment snapshot and use a CUDA-enabled PyTorch installation. Configure the local data and output paths in [global_curve_newdatasets.yml](01_indoor_experiments/DPR-Net/scripts/project/global_curve_newdatasets.yml). Training expects 766 pairs of NAFNet outputs and ground-truth images, with a separate set of 166 validation pairs.

```shell
cd 01_indoor_experiments/DPR-Net/scripts/project
python scripts/build_proxy_data.py --config global_curve_newdatasets.yml
python scripts/train_global_curve_newdatasets.py --config global_curve_newdatasets.yml
python scripts/validate_fullres_newdatasets.py --config global_curve_newdatasets.yml
```

Full-resolution validation selects among the top three candidates by scene-averaged PSNR and writes `best_fullres.pth`. For the paper's 240-image test, edit [global_curve_test240_local.yml](01_indoor_experiments/DPR-Net/scripts/project/global_curve_test240_local.yml). Point `paths.checkpoint_root` to the directory containing that checkpoint and `paths.six_metric_common` to this repository's `04_evaluation/paper_metrics.py`. Under `test_10scenes`, set `manifest`, `input_dir`, `gt_dir`, `baseline_dir` (NAFNet outputs) and `output_dir`. Use this test configuration on both Windows and Linux.

```shell
python scripts/test_newdatasets.py --config global_curve_test240_local.yml
```

The script writes corrected PNGs to `restored/` and the per-image curves to `curve_knots.json` before exporting comparison spreadsheets. The bundled metric helper lacks spreadsheet styling symbols used by that final export. The standalone Table 1 evaluator above can score the saved PNGs independently.

## Other experiments

- **Ablations.** Set the paths in [config.yml](03_ablation_studies/config.yml), then run `python run.py test` inside each ablation directory. Update [table3.json](04_evaluation/table3.json) with all four restored-image directories, including the DPR-Net `restored/` directory. From the repository root, run `python 04_evaluation/evaluate_paper.py --config 04_evaluation/table3.json`.
- **Outdoor generalization.** The intended pipeline runs NAFNet first and applies DPR-Net to the saved NAFNet images. The archived outdoor driver passes the raw input to the `Ours` branch. It also references an unbundled historical NAFNet script and AirNet brightness helper. The outdoor driver requires these issues to be resolved before it can reproduce the paper's comparison.
- **Complexity.** Edit the [benchmark configuration](05_complexity_benchmark/config.json), then run `python 05_complexity_benchmark/benchmark.py --output benchmark_results` from the repository root. Defaults cover NAFNet and the two-stage DPR-Net pipeline, with 10 warm-up iterations and three repeats. Image decoding is excluded from timing.

See the [reproduction notes](REPRODUCTION.txt) for baseline entry points and checkpoint provenance. The [file index](file_index.csv) lists repository files, byte sizes and SHA-256 hashes.
