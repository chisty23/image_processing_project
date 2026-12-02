# Pediatric Chest X-Ray Classification (`DenseNet121` + 3-Stage Spatial Filtering)

1. Install dependencies with `pip install -r requirements.txt` and place the dataset under `./chest_xray/` (`train/`, `val/`, `test/`).
2. **Stage 1 (CPU Laptop):** Run `python stage1_cpu_preprocessing.py` to generate dataset metrics and filter comparison plots in `outputs/plots/`.
3. **Stage 2 (GPU PC):** Run `python stage2_gpu_experiments.py` to train and evaluate Raw vs. 3-Filter `DenseNet121` models and save results to `outputs/`.
4. **Notebook Submission:** Open `pneumonia_densenet_experiment.ipynb` in Jupyter to execute or inspect Stage 1 and Stage 2 end-to-end.
