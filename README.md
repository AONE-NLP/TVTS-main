<h1 align="center"><img src="./assets/tvts-logo.png" width="28" alt=""> TVTS</h1>
<p align="center"><strong>Learning Time-Varying Dynamics and Directed Cross-Variable Dependencies<br>for Multivariate Time Series Forecasting</strong></p>
<p align="center"><strong>ICLR 2027</strong> · Official PyTorch implementation</p>
<p align="center">
  Peng He<sup>1</sup>, Yanglei Gan<sup>2</sup>, Yao Liu<sup>1</sup>, Run Lin<sup>3</sup>, Peiyuan Jiang<sup>1</sup>, Qiao Liu<sup>1,*</sup><br>
  <sup>1</sup> University of Electronic Science and Technology of China · <sup>2</sup> Southwest University of Nationalities · <sup>3</sup> Zhejiang University<br>
  <sub>* Corresponding author</sub>
</p>
<p align="center"><a href="https://openreview.net/pdf?id=Vc0gD44udA"><strong>Paper (PDF)</strong></a> · <a href="#quick-start">Quick start</a> · <a href="#benchmark-results">Results</a> · <a href="#additional-experiments">Additional experiments</a> · <a href="#paper-figure-index">Figures</a> · <a href="#repository-map">Code</a> · <a href="#citation">BibTeX</a></p>

A traffic disturbance can reach sensor B before sensor A, even when their traces look alike. Likewise, a frequency that matters near the end of the observation window need not matter equally near its beginning. **TVTS learns both which frequencies matter at each time position and which variables help predict others.** It combines the two in a multi-step forecast without requiring a known graph or future observations.

[![TVTS architecture: the time-varying filter, directed variable graph, topology-guided fusion, and residual spectral prediction head.](./assets/figures/02-tvts-architecture.png)](./assets/figures/02-tvts-architecture.png)

*Figure 2.* Read the center column from input to output. Panel **(a)** expands the temporal filter, **(b)** the directed variable relationships, and **(c)** the residual forecast head. [Jump to the forward pass.](./models/TVTS.py#L260-L296)

**Paper highlights.** Across four forecast horizons, TVTS achieves the lowest error on **15/16** long-horizon dataset–metric pairs and **8/8** short-horizon PEMS pairs among the methods compared. On the Elbe flood event, learned weights favor the physical flow direction on **26/42** known edges. The first two results measure forecast accuracy; the third measures directional agreement, not causal discovery.

**In this release:** the forecasting model, a training and evaluation CLI, [12 TVTS benchmark scripts](./scripts/TVTS/), four ETT CSVs and one Electricity CSV, the final paper, and its seven main-text figures. Pretrained weights and the river-analysis pipeline are **not** bundled. Start with the [CPU example](#quick-start) to train and reload your own checkpoint.

## How TVTS works

A batch of histories has shape `[B, L, C]`; the model returns forecasts of shape `[B, H, C]`. Here `L` is the look-back length, `H` the forecast horizon, and `C` the variable count. The time axis in TVCF and the variable axis in DGC are **different graphs**: one encodes temporal shifts, the other learns predictive relationships between channels.

| Paper component | What the implementation does | Go to source |
| :--- | :--- | :--- |
| **Time-Varying Convolutional Filter (TVCF)** | Normalize each series with RevIN. On a directed time cycle, mix shared complex spectral bases using coefficients indexed by relative time position. The same frequency can receive different responses at different positions. These coefficients are learned across samples, not generated anew for each input. | [`RevIN`](./layers/RevIN.py#L7-L94) · [`TVLayer`](./models/TVTS.py#L103-L176) |
| **Directed Geometric Clustering (DGC) and topology-guided fusion** | Give each variable two embeddings, compute affinities for ordered pairs, and use the resulting relation weights to modulate cross-variable attention. In the relation matrix, row `i`, column `j` weights the contribution **from `j` to `i`**. | [`GeometricGraphLearning`](./models/TVTS.py#L9-L28) · [`FullAttention`](./layers/masked_attention.py#L68-L95) |
| **Frequency-Domain Residual Prediction (FDRP)** | Each spectral block reconstructs part of the history and contributes a forecast. Subtract its historical reconstruction before the next block, sum the future contributions, and undo RevIN. | [`Block`](./models/TVTS.py#L49-L86) · [`Model.forward`](./models/TVTS.py#L260-L296) |

**What “top-k” means here:** DGC retains the top-k **affinity scores** in each row, sets the others to zero, and then applies a row-wise softmax. The selected scores are sparse; the resulting weights are dense. It is not a hard mask allowing only k messages.

## Quick start

Run the commands from the directory containing [`run.py`](./run.py). This example needs no GPU, network download, or pretrained checkpoint **once the environment is installed**. It uses 240 hourly observations from the included ETTh1 file to check the full path from CSV to saved predictions. For a benchmark run, use the [full ETTh1 profile](#train-on-a-benchmark) instead.

### 1. Install the reference environment

```bash
conda create -n tvts python=3.8 -y
conda activate tvts
python -m pip install -r requirements.txt
python run.py --help
```

The CPU example was tested with Python 3.8.20, PyTorch 2.4.1 and NumPy 1.24.3. The [requirements file](./requirements.txt) also includes dependencies imported by the shared loaders and model registry. For GPU training, use a PyTorch 2.4.1 build compatible with your CUDA installation. This runner selects CUDA when available and otherwise uses CPU; it has no Apple MPS backend.

### 2. Train, test, and reload a small model

The commands below use Bash or Zsh. The small CSV is a copy: the original [ETTh1 dataset](./dataset/ETT-small/ETTh1.csv) is not changed. Use `custom` for this demonstration because the regular ETTh1 loader expects fixed calendar-length splits.

```bash
mkdir -p dataset/demo
head -n 241 dataset/ETT-small/ETTh1.csv > dataset/demo/etth1_240.csv

smoke=(
  --model TVTS --model_id smoke --data custom
  --root_path ./dataset/demo --data_path etth1_240.csv --features M
  --seq_len 24 --label_len 12 --pred_len 12 --enc_in 7 --dec_in 7 --c_out 7
  --M 8 --num_hidden_layers 1 --num_blocks 1 --d_model 32 --d_ff 64
  --n_heads 4 --e_layers 1 --k_neighbors 2 --batch_size 8 --train_epochs 1
  --checkpoints ./demo_checkpoints
)
CUDA_VISIBLE_DEVICES="" python run.py "${smoke[@]}" --is_training 1
CUDA_VISIBLE_DEVICES="" python run.py "${smoke[@]}" --is_training 0
```

**Expected:** the loader prints `train 133`, `val 13`, `test 37` (window counts). The first command trains for one epoch, reloads the best validation checkpoint, then tests. The second command starts a new process and tests that checkpoint without training. Both produce a prediction array of shape **`(37, 12, 7)`**; the two sets of predictions matched in the CPU check. This example validates the pipeline, **not** the paper's benchmark scores.

## Datasets and launchers

The table lists the exact filenames expected by the supplied scripts. Run a script from the repository root, not from inside `scripts/TVTS/`. The [ETT upstream repository](https://github.com/zhouhaoyi/ETDataset) and [Autoformer data collection](https://drive.google.com/drive/folders/1ZOYpTUa82_jCcxIdTmyr0LXQfvaM9vIy) are sources for the standard CSV benchmarks. Place separately obtained files at the paths shown below; the launcher does not download them.

| Dataset | Input under `dataset/` | Variables | In this release? | TVTS script |
| :--- | :--- | ---: | :--- | :--- |
| ETTh1 | `ETT-small/ETTh1.csv` | 7 | Included | [ETTh1](./scripts/TVTS/TVTS_ETTh1.sh) |
| ETTh2 | `ETT-small/ETTh2.csv` | 7 | Included | [ETTh2](./scripts/TVTS/TVTS_ETTh2.sh) |
| ETTm1 | `ETT-small/ETTm1.csv` | 7 | Included | [ETTm1](./scripts/TVTS/TVTS_ETTm1.sh) |
| ETTm2 | `ETT-small/ETTm2.csv` | 7 | Included | [ETTm2](./scripts/TVTS/TVTS_ETTm2.sh) |
| Electricity (ECL) | `electricity/electricity.csv` | 321 | Supply separately | [ECL](./scripts/TVTS/TVTS_ECL.sh) |
| Exchange | `exchange_rate/exchange_rate.csv` | 8 | Supply separately | [Exchange](./scripts/TVTS/TVTS_Exchange.sh) |
| Weather | `weather/weather.csv` | 21 | Supply separately | [Weather](./scripts/TVTS/TVTS_Weather.sh) |
| Traffic | `traffic/traffic.csv` | 862 | Supply separately | [Traffic](./scripts/TVTS/TVTS_Traffic.sh) |
| PEMS03 | `PEMS/PEMS03.npz` | 358 | Supply separately | [Pems03](./scripts/TVTS/TVTS_Pems03.sh) |
| PEMS04 | `PEMS/PEMS04.npz` | 307 | Supply separately | [Pems04](./scripts/TVTS/TVTS_Pems04.sh) |
| PEMS07 | `PEMS/PEMS07.npz` | 883 | Supply separately | [Pems07](./scripts/TVTS/TVTS_Pems07.sh) |
| PEMS08 | `PEMS/PEMS08.npz` | 170 | Supply separately | [Pems08](./scripts/TVTS/TVTS_Pems08.sh) |

**Splits and preprocessing** ([loader source](./data_provider/data_loader.py)):

- **ETT:** hourly (`h`) or 15-minute (`m`) observations; fixed train/validation/test boundaries of 12/4/4 months using 30-day months. With `L=H=96`, the hourly ETTh1 loader yields 8,449 training windows and 2,785 each for validation and test.
- **Custom CSV:** a parseable `date` column first, followed by numeric variables. Sort chronologically before loading. The `custom` loader splits rows approximately 70/10/20%. Set `--enc_in` to the number of input variables, not counting `date`; `--features M` forecasts all of them. The ETT and `custom` loaders let validation/test windows look back into the preceding split for input history.
- **PEMS:** use an NPZ archive with key `data` and shape `[time, sensors, features]`. The loader uses `data[:, :, 0]`, splits chronologically 60/20/20%, and forms windows *within* each segment. PEMS NPZ and the 862-variable Traffic CSV are not interchangeable.
- The scaler is fit on training rows only. Test metrics use the standardized scale unless `--inverse` is passed. All 12 benchmark launchers use `--task_name long_term_forecast`, **including PEMS**; the separate `short_term_forecast` driver is for M4.

## Train on a benchmark

### ETTh1, 96 input steps → 96 forecast steps

The command below follows the [first ETTh1 experiment](./scripts/TVTS/TVTS_ETTh1.sh#L5-L33). It trains a new model. If using one visible CUDA device, select it as `--gpu 0`; CPU is used automatically if CUDA is unavailable.

```bash
python -u run.py --task_name long_term_forecast --is_training 1 \
  --model TVTS --model_id ETTh1_96_96 --data ETTh1 --features M \
  --root_path ./dataset/ETT-small --data_path ETTh1.csv \
  --seq_len 96 --label_len 48 --pred_len 96 --enc_in 7 --dec_in 7 --c_out 7 \
  --factor 3 --M 64 --num_hidden_layers 4 --num_blocks 3 --k_neighbors 2 \
  --d_model 512 --d_ff 1024 --e_layers 3 --n_heads 8 --beta 0.3 \
  --batch_size 16 --learning_rate 0.001 --dropout 0.15 --itr 1 --des exp
```

To evaluate **your own** best checkpoint later, repeat the same command with `--is_training 0` and the same `--checkpoints` directory. Keep the data, architecture, hyperparameters and `model_id` unchanged. The runner derives the checkpoint path from the experiment settings; evaluation-only mode selects repetition `0`. There is no automatic download of weights or optimizer-state resume.

### All four horizons

```bash
bash scripts/TVTS/TVTS_ETTh1.sh
```

Long-horizon scripts train separate models for **96, 192, 336, 720** future steps; PEMS scripts use **12, 24, 48, 96**. Each profile can change more than `pred_len`. For example, ETTh1 H192 uses fewer prediction and fusion blocks than H96. PEMS04 includes three **different** configurations at H96, not three repeats of one setting. Several non-ETT scripts select a machine-specific GPU index (e.g. `--gpu 5` for ECL); change it to an available index before running on another machine.

| ETTh1 H96 setting | Value | Controls |
| :--- | :--- | :--- |
| `M` / `num_hidden_layers` | 64 / 4 | Number of spectral bases per temporal layer / temporal depth |
| `k_neighbors` / `e_layers` | 2 / 3 | Retained affinity scores per variable / fusion depth |
| `num_blocks` | 3 | Residual spectral forecast blocks |
| `d_model` / `d_ff` / `n_heads` | 512 / 1024 / 8 | Fusion width / feed-forward width / attention heads |
| `beta` / `alpha` | 0.3 / 0.0001 | Frequency-error weight / basis penalty weight |
| `train_epochs` / `patience` | 100 / 3 | Maximum epochs / early stopping on validation MSE |

**Training protocol.** The default full-precision path uses Adam. It combines time-domain MSE, the mean absolute difference of the complex forecast and target rFFT coefficients, and an optional soft orthogonality penalty on the spectral bases. Keep `--use_amp` off for this objective: the AMP branch uses MSE alone. The runner fixes the initial random seed at 2021. It prints test loss each epoch but selects the checkpoint by **validation MSE**. Training and validation drop incomplete batches; final testing uses batch size one in chronological order.

### Where outputs go

| Artifact | Contents |
| :--- | :--- |
| `checkpoints/<setting>/checkpoint.pth` | Best validation model's state dictionary. `--checkpoints` changes this root; the quick start uses `demo_checkpoints/`. |
| `results/<setting>/metrics.npy` | Five values in order: **MAE, MSE, RMSE, MAPE, MSPE**. MSE is at index `1`, not `0`. |
| `results/<setting>/pred.npy`, `true.npy` | Forecast and target arrays, both `[test windows, H, output variables]`. Large datasets can require substantial memory and disk space. |
| `test_results/<setting>/*.pdf` | History plus forecast/target for the last channel, plotted every 20 test windows. These are generated by your run, not the figures from the paper. |
| `result_long_term_forecast.txt` | Appended experiment identifiers and final MSE/MAE. |

`<setting>` is printed when training and testing start. If you are changing an experiment, choose a fresh `--model_id` to avoid replacing earlier arrays or weights.

## Benchmark results

These are **published results from Tables 2 and 3** of the [paper](./iclr2027_TVTS-7.pdf), not output from the CPU example. Each number is the mean of the reported metric over **four horizons** at a fixed look-back of 96. Lower is better. Bold indicates the best value among the methods in the corresponding paper table.

| Long horizon · `H = 96, 192, 336, 720` | MSE ↓ | MAE ↓ |
| :--- | ---: | ---: |
| ETTm1 | **0.375** | **0.386** |
| ETTm2 | **0.270** | **0.315** |
| ETTh1 | **0.428** | **0.426** |
| ETTh2 | **0.363** | **0.390** |
| Electricity (ECL) | **0.157** | **0.249** |
| Exchange | **0.334** | **0.390** |
| Traffic | 0.428 | **0.277** |
| Weather | **0.240** | **0.267** |

On Traffic, DistDF has the lowest MSE (**0.417**), while TVTS has the lowest MAE. For a single-horizon comparison, use **Table 8, p. 27**: for instance, ETTh1 H96 is **0.367 / 0.389**, not the four-horizon average above.

| Short horizon · `H = 12, 24, 48, 96` | MSE ↓ | MAE ↓ |
| :--- | ---: | ---: |
| PEMS03 | **0.120** | **0.226** |
| PEMS04 | **0.112** | **0.215** |
| PEMS07 | **0.103** | **0.203** |
| PEMS08 | **0.145** | **0.229** |

On PEMS07, TVTS reduces horizon-averaged MSE by **14.9%** relative to Fredformer (0.121 → 0.103). See **Table 10, p. 30** for the individual horizons. These two main tables cover 12 of the paper's 17 forecasting datasets.

<details>
<summary><strong>Ablation on Electricity (Table 4)</strong></summary>

| Configuration | MSE ↓ | MAE ↓ |
| :--- | ---: | ---: |
| Full TVTS | **0.157** | **0.249** |
| Without FDRP | 0.160 | 0.254 |
| Without TVCF | 0.172 | 0.263 |
| Without DGC | 0.184 | 0.269 |
| Full attention instead of topology-guided attention | 0.175 | 0.263 |

Removing DGC increases ECL MSE from 0.157 to 0.184 (**17.2%** relative to full TVTS). Table 4 contains the corresponding ablations for six more datasets.

</details>

## Additional experiments

[Sensitivity](#parameter-sensitivity) · [River flow](#directional-agreement-on-the-elbe) · [Training efficiency](#training-efficiency-on-electricity)

### Parameter sensitivity

How many spectral bases and neighbors does TVTS need? Figure 5 varies the number of TVCF bases (`--M`) and the number of DGC affinity scores retained per variable (`--k_neighbors`). The look-back is fixed at 96; MSE (bars, left axis) and MAE (line, right axis) are averaged over forecast horizons 96, 192, 336, and 720. Lower is better on both axes.

<p align="center"><a href="./assets/figures/05-parameter-sensitivity.png"><img src="./assets/figures/05-parameter-sensitivity.png" width="640" alt="Figure 5: MSE and MAE reach their minima at different basis and neighbor counts on Electricity and ETTh2."></a></p>

| Dataset | Spectral bases tested | Best `M` in sweep | Neighbors tested | Best `k` in sweep |
| :--- | :--- | ---: | :--- | ---: |
| Electricity (321 variables) | 16, 32, 64, 128, 256 | **128** | 5, 10, 15, 20, 25 | **10** |
| ETTh2 (7 variables) | 16, 32, 64, 128, 256 | **32** | 1, 2, 3, 4, 5 | **2** |

The largest setting is not the best on either dataset. Electricity benefits from more bases and a broader neighborhood than ETTh2 in these sweeps. These are **four-horizon averages**, not prescriptions for every single horizon; see the [ECL](./scripts/TVTS/TVTS_ECL.sh) and [ETTh2](./scripts/TVTS/TVTS_ETTh2.sh) scripts for the individual training profiles.

### Directional agreement on the Elbe

Can a model trained only to forecast discharge distinguish upstream from downstream? On the [CausalRivers](https://github.com/CausalRivers/causalrivers) Elbe flood event, the study uses **42 gauges**, a chronological **70/20/10%** train/validation/test split, 96 input steps and 24 forecast steps. The physical flow graph is **not** supplied during training.

<p align="center"><a href="./assets/figures/06-elbe-flow.png"><img src="./assets/figures/06-elbe-flow.png" width="920" alt="Figure 6: physical upstream-to-downstream edges, the same pairs without orientation, and the flow orientations preferred by DGC."></a></p>

Figure 6 compares **(a)** the physical directions, **(b)** the same connections without a preferred direction, and **(c)** DGC's preference. For a known edge `u → v`, agreement requires `W[v, u] > W[u, v]` because rows receive and columns send. DGC favors the physical direction on **26 of 42 reference edges (61.9%)**. Red arrows show agreement; gray arrows show disagreement. The test scores orientation **on known edges**—it does not test recovery of the entire network or establish causality. See Section 5.5 and Appendix J.4 of the [paper](./iclr2027_TVTS-7.pdf) for the river experiments.

### Training efficiency on Electricity

Figure 7 compares three quantities on ECL: forecasting MSE (vertical axis), **training time per iteration** (horizontal axis), and **training GPU memory** (bubble size). The table transcribes selected labels from the paper's NVIDIA A100 experiment; these are not inference timings or measurements from the CPU quick start.

<p align="center"><a href="./assets/figures/07-ecl-efficiency.png"><img src="./assets/figures/07-ecl-efficiency.png" width="680" alt="Figure 7: ECL forecast MSE against training time per iteration. Bubble size encodes training GPU memory."></a></p>

| Model | Training time (ms/iteration) ↓ | Training GPU memory (G, as reported) ↓ |
| :--- | ---: | ---: |
| TVTS | 33 | **0.44** |
| Fredformer | **26** | 1.24 |
| FilterTS | 51 | 1.13 |
| PatchTST | 65 | 3.02 |
| Crossformer | 587 | 13.15 |

TVTS uses the least training memory among the plotted methods, but it is **not the fastest per iteration**: Fredformer takes 26 ms versus 33 ms for TVTS. Compared with PatchTST, TVTS takes about half the iteration time (33 vs. 65 ms) and uses about one-seventh of the memory (0.44 vs. 3.02 G). See Section 5.6 and Table 23 of the [paper](./iclr2027_TVTS-7.pdf) for the efficiency analysis.

## Paper figure index

All seven figures below are cropped from the **main text of the [final PDF](./iclr2027_TVTS-7.pdf)**. Select a figure to open the full-resolution PNG. Each file lives in [`assets/figures/`](./assets/figures/); none depends on an external image host.

| Figure | PDF page | What to look for |
| :--- | ---: | :--- |
| [1 · Traffic motivation](./assets/figures/01-traffic-motivation.png) | 1 | Propagation along B → A → F and C → E. The order is invisible to a symmetric similarity score. |
| [2 · Architecture](./assets/figures/02-tvts-architecture.png) | 4 | The time filter, variable graph and residual prediction head; see the [paper-to-code map](#how-tvts-works). |
| [3 · Weather filters](./assets/figures/03-weather-filters.png) | 8 | Read down one frequency column to compare fixed and position-dependent responses. |
| [4 · PEMS07 dependencies](./assets/figures/04-pems07-dependencies.png) | 9 | C251/C256 have similarity 0.9 but learned weights 0.3 and 0.1 in opposite directions. |
| [5 · Sensitivity](./assets/figures/05-parameter-sensitivity.png) | 9 | The best `M` and `k_neighbors` in the sweeps differ between ECL and ETTh2. |
| [6 · Physical river flow](./assets/figures/06-elbe-flow.png) | 9 | On 42 known Elbe edges, 26 prefer the observed flow direction. Ground-truth directions were not used in training. |
| [7 · Efficiency](./assets/figures/07-ecl-efficiency.png) | 10 | ECL: **33 ms per training iteration**, **0.44 G training GPU memory** in the paper's setup; not inference latency. |

[![Weather: fixed spectral response versus a response that changes across relative time steps.](./assets/figures/03-weather-filters.png)](./assets/figures/03-weather-filters.png)

*Figure 3 · Time.* A fixed filter produces vertical bands because its response repeats over the history window. TVCF can vary that response along the vertical time axis.

[![PEMS07: symmetric sensor-space similarity beside the asymmetric learned relationship weights.](./assets/figures/04-pems07-dependencies.png)](./assets/figures/04-pems07-dependencies.png)

*Figure 4 · Variables.* Compare the highlighted sensor pair with its transpose: the similarity is reciprocal, but the learned relationship need not be.

<details>
<summary><strong>View Figure 1 · Traffic propagation</strong></summary>

The highlighted time intervals correspond to the two paths in the road map.

<p align="center"><img src="./assets/figures/01-traffic-motivation.png" width="520" alt="Traffic sensor map and traces showing B to A to F and C to E propagation."></p>

</details>

## Repository map

| If you want to… | Start here |
| :--- | :--- |
| Trace a forecast from CLI to output | [`run.py`](./run.py) → [model registry](./exp/exp_basic.py) → [training and test loop](./exp/exp_long_term_forecasting.py) → [`TVTS.Model`](./models/TVTS.py#L179-L296) |
| Change splits, scaling or window shapes | [Dataset registry and batch policy](./data_provider/data_factory.py) · [loader implementations](./data_provider/data_loader.py) |
| Change a model component | [Core model](./models/TVTS.py) · [attention](./layers/masked_attention.py) · [RevIN](./layers/RevIN.py) |
| Reproduce a dataset/horizon configuration | [TVTS launchers](./scripts/TVTS/) · [dataset-to-script index](#datasets-and-launchers) |
| Inspect how metrics, checkpoints and plots are produced | [Metrics](./utils/metrics.py) · [early stopping and plotting](./utils/tools.py) |
| Inspect baseline implementations | [Model directory](./models/) · [PaiFilter scripts](./scripts/PaiFilter/) · [TexFilter scripts](./scripts/TexFilter/). These baseline scripts use `../dataset/`; adjust paths to `./dataset/` for data inside this repository and check their GPU settings. Their presence does not imply that every paper baseline is included. |

## Citation

```bibtex


```

## Acknowledgments

We thank the authors of [Time-Series-Library](https://github.com/thuml/Time-Series-Library), [Autoformer](https://github.com/thuml/Autoformer), [Informer](https://github.com/zhouhaoyi/Informer2020), [FEDformer](https://github.com/MAZiqing/FEDformer), [Pyraformer](https://github.com/ant-research/Pyraformer), [LTSF-Linear](https://github.com/cure-lab/LTSF-Linear), [TimesNet](https://github.com/thuml/TimesNet), [PatchTST](https://github.com/yuqinie98/PatchTST), [iTransformer](https://github.com/thuml/iTransformer), [FreTS](https://github.com/aikunyi/FreTS), and [FITS](https://github.com/VEWOXIC/FITS) for sharing their implementations and benchmark resources. We also thank the [ETT](https://github.com/zhouhaoyi/ETDataset) and [CausalRivers](https://github.com/CausalRivers/causalrivers) authors for their datasets. Third-party code and data retain their respective terms.
