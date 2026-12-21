# MCG-Former

PyTorch training and held-out evaluation of MCG-Former for lithium-ion battery remaining useful life (RUL) prediction. The two datasets use separate leave-one-cell-out experiments. Prepared inputs are included in this distribution.

## Run

Python 3.9.23, NumPy 1.24.4 and PyTorch 2.7.1+cu118 on Windows with CPU execution and two threads match the recorded NASA environment. The CALCE run also used CPU, two threads, NumPy 1.24.4 and PyTorch 2.7.1+cu118. Reuse the original environment when possible.

```bash
python -m pip install -r requirements.txt
python run.py --mode train
python run.py --mode test
```

- `train` fits missing folds, saves the validation-selected weights and evaluates the held-out cells. Running the same command again resumes at completed folds. Use a different `--output` directory for a clean run or changed code, device or environment.
- `test` loads saved weights only. Specify the same seeds, datasets and output root used for training. No pretrained weights are included.
- `python run.py --mode smoke` checks both pipelines with two minibatches per fold and separate output folders. Never report smoke metrics.
- Options include `--dataset nasa`, `--dataset calce`, `--seeds 42 123`, `--device cuda`, and `--threads 2`. Default training uses both datasets, CPU and all five seeds.
- The default training summary is `outputs/train/all_seeds/both/summary.csv`. Each dataset has predictions, trajectories, per-seed means, inner validation logs and run settings. Model weights are under `outputs/weights/`.

## Protocol

| Dataset | Cells | Inputs | Starts | Inner ensemble |
|---|---|---|---|---|
| NASA | B0005, B0006, B0007, B0018 | voltage, current, temperature, IC proxy | 30, 50, 70 | 3 models per start |
| CALCE | CS2_33 to CS2_38 | voltage, current, IC proxy | 300, 400, 500 | 5 models shared across starts |

Each file contains discharge traces resampled to 100 points. NASA files contain SOH and an endpoint calculated with a centered three-cycle average and two consecutive subthreshold values (1.40 Ah, 1.44 Ah for B0007). CALCE files contain capacities and the first of two consecutive cycles at or below 0.880 Ah. The loader checks the endpoints against the study split. Input and target SOH are unsmoothed. Only the 20 most recent cycles ending at the start enter inference.

The final outer-fold hyperparameters are in `mcgformer/protocol.py`. Each inner split excludes the test cell and rotates the validation cell. Selection minimizes validation AE, then RMSE and MAE within a tolerance of 0.0001. RUL AE uses the rounded mean of direct predictions, without clipping to the target. SOH RMSE and MAE use the mean trajectory over the first min(180, true RUL) steps. Dataset summaries average cell-start cases within each seed, then report the mean and sample SD across seeds.

All five seeds (42, 123, 2024, 2025, 3407) are fitted afresh on a clean run (180 NASA fits and 150 CALCE fits). The manuscript protocol reused the original selected CALCE seed-42 predictions. This implementation trains that seed too. Software, hardware and numerical variation can change checkpoints and results. Only the full model is included.

## Data sources

- B. Saha and K. Goebel, Battery Data Set, NASA Ames Research Center, 2007. [NASA Li-ion Battery Aging Datasets](https://data.nasa.gov/dataset/li-ion-battery-aging-datasets)
- University of Maryland, Center for Advanced Life Cycle Engineering. [CALCE CS2 battery data](https://calce.umd.edu/battery-data)

The prepared data are derived from these sources. Retain attribution and check the source terms before redistributing them.
