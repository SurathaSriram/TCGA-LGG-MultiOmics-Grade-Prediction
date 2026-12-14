# TCGA-LGG Multi-Omics Grade Prediction

This project compares single-omics and multi-omics models for Grade II versus Grade III glioma classification in TCGA-LGG. The cohort includes 408 development patients and 102 test patients.

## Analysis workflows

| Workflow | Entry point | Selection and outputs |
| --- | --- | --- |
| Data processing | [Single-omics preprocessing](notebooks/data_processing/Preprocessing.ipynb) and [MOGONET input checks](notebooks/data_processing/check_mogonet_inputs.ipynb) | The preprocessing notebook prepares the single-omics inputs. The input check validates the existing MOGONET matrices and split. |
| Single omics | [Nested cross-validation notebook](notebooks/single_omics/Updated_Single_Omics_w_CV.ipynb) | Compares elastic net, linear SVM, and random forest with two feature selectors. The inner model searches use AUROC. The notebook selects the reported baseline for each omics type by mean outer-fold accuracy and writes outputs to results/single_omics/. |
| DIABLO | [Model and evaluation](scripts/diablo/diablo.R) and [plots](scripts/diablo/diablo_plots.R) | Selects keepX by mean CV accuracy. [Saved test metrics](results/diablo/diablo_final_test_results.csv) and [CV summary](results/diablo/diablo_keepx_sweep_summary.csv). |
| MOGONET | [Feature sweep](notebooks/mogonet/01_mogonet_supervised_feature_sweep.ipynb), [architecture selection](notebooks/mogonet/02_mogonet_supervised_model_selection.ipynb), and [final evaluation](notebooks/mogonet/03_mogonet_supervised_final_evaluation.ipynb) | Tunes feature count, GCN depth, and neighborhood size using mean validation AUROC with the original aggregation rule. Final evaluation uses learnable weights per omics type. [Feature sweep](results/mogonet/reported/feature_sweep_summary.csv), [architecture comparison](results/mogonet/reported/model_selection_summary.csv), and [test metrics](results/mogonet/reported/test_summary.csv). |

The two original model notebooks remain in [archive/](archive/). They document early experiments.

## Data setup

Obtain the [TCGA-LGG data from the NCI Genomic Data Commons](https://portal.gdc.cancer.gov/projects/TCGA-LGG) and the project-specific split and input matrices from the team. See the preprocessing notebook for the team's original shared download links.

| Local path | Input |
| --- | --- |
| data/splits/tcga_lgg_data_splits.csv | Shared patient split and fold manifest with patient_id, label, split, and fold. |
| data/raw/clinical.tsv | Clinical table read by the single-omics preprocessing notebook. |
| data/intermediate/ | rna_expr_tpm.parquet, mirna_expr_rpm.parquet, and methylation_filtered.parquet for the single-omics preprocessing notebook. |
| data/single_omics/ | Six train/test Parquets written by the single-omics preprocessing notebook. |
| data/diablo/ | Six DIABLO input Parquets named {rna,mirna,meth}_{train,test}.parquet. Use the input version from the DIABLO run. The R script expects a patient_id column. |
| data/preprocessed/ | Six MOGONET input Parquets named {rna,mirna,meth}_{train,test}.parquet. Use the supplied matrices from the MOGONET workflow. |

For the single-omics workflow, the preprocessing notebook applies missing-value filtering, median imputation, and variance filtering using the development data. The MOGONET workflow starts from the separate preprocessed inputs. An earlier methylation variance screen used the full cohort without tumor grade labels. The upstream t-test for the supplied MOGONET matrices used development labels. The resulting MOGONET cross-validation scores are useful for tuning and should be interpreted in light of that upstream screening.

## Environment setup

### Python for Single Omics and MOGONET

Use Python 3.12. The notebook checks used Python 3.12.6 on Windows. Create a fresh environment and install the pinned packages from the repository root.

~~~powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
~~~

On macOS or Linux, use python3.12 to create the environment and .venv/bin/python to install the packages. In VS Code, select the .venv Python interpreter as the notebook kernel.

If Windows reports WinError 206 while installing PyTorch, use a shorter environment path and select that interpreter in VS Code.

~~~powershell
$projectVenv = Join-Path $env:USERPROFILE ".tcga-lgg-venv"
py -3.12 -m venv $projectVenv
& "$projectVenv\Scripts\python.exe" -m pip install -r requirements.txt
~~~

### R for DIABLO

Install [R](https://www.r-project.org/) and run these commands in the R console. [Bioconductor](https://bioconductor.org/packages/mixOmics/) provides mixOmics for compatible R releases.

~~~r
install.packages(c("arrow", "ggplot2", "BiocManager"), repos = "https://cloud.r-project.org")
BiocManager::install("mixOmics")
~~~

## Run the workflows

- **Single omics** starts with the preprocessing notebook and then runs the nested CV notebook. The latter produces the B1–B3 test table.
- **DIABLO** uses the R packages arrow, mixOmics, and ggplot2. From the repository root, run the following commands. The plot script can also run on the saved DIABLO result tables alone.

  ~~~sh
  Rscript scripts/diablo/diablo.R
  Rscript scripts/diablo/diablo_plots.R
  ~~~

- **MOGONET** starts with the input check. Run the three numbered notebooks in order. Set MOGONET_FEATURE_RUN to the new feature sweep folder name before notebook 02, and MOGONET_MODEL_RUN to the new architecture selection folder name before notebook 03. You can also set FEATURE_RUN and MODEL_RUN directly in the corresponding notebooks. Generated run folders stay local under results/mogonet/. The reported summaries can be read directly from GitHub.

## Report comparison

[Reported test results notebook](notebooks/reported_results.ipynb) shows the saved metrics and figure directly in GitHub.

[Comparison scores](results/comparison/test_model_metrics.csv) and [test performance figure](results/comparison/test_model_comparison.png) summarize the final models. To regenerate the figure using the saved aggregate scores, run:

~~~sh
python results/comparison/plot_test_model_comparison.py
~~~
