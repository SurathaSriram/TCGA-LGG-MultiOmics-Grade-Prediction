# TCGA-LGG-MultiOmics-Grade-Prediction
Comparing single-omics models, DIABLO, and MOGONET for Grade 2 vs Grade 3 classification in TCGA-LGG using RNA-seq, miRNA-seq, and DNA methylation.

1) Download RNA-seq, miRNA-seq, methylation, and clinical grade data 
2) Map data to patient IDs and match patients across datasets
3) Split patients into training (80%) and test (20%)
4) Identify features with 10% or more missing values from training data and remove the same features from training and test
5) Calculate the median of each remaining feature using only training patients. Use those same medians to fill missing values in both training and test datasets.
6) Top k (2000) Variance filtering with all 3 datasets on 80% training data
