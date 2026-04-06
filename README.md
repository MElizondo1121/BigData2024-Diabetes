# AI/ML Pipeline for Predicting Diabetic Readmissions From CMS OASIS

Code and resources accompanying the poster **"AI/ML Pipeline for Predicting Diabetic Readmissions From CMS OASIS"** presented at **2024 IEEE International Conference on Big Data (IEEE BigData2024)**.

## Purpose

This repository provides the implementation used to generate the results and figures shown in the poster.  
Its main purpose is to make the workflow reproducible and to support further research and extensions based on our work.

## Objectives

The key objectives of this project are to:

- **Implement** a data processing and modeling pipeline for [briefly describe your domain/problem].  
- **Evaluate** the impact of [method / intervention / model] using large-scale data from [data source, e.g., districts, sensors, logs].  
- **Analyze** performance under different settings (e.g., baselines, ablations, sensitivity analyses).  
- **Enable reuse** by providing clear configuration, scripts, and documentation so others can adapt the pipeline to similar datasets.

## Repository structure

```text
BigData2024-Diabetes/
│
├── docs/                     # Documentation, posters, and paper
│   ├── 2024BigDataPoster.pdf
│   ├── 2024BigDataPoster.pptx
│   ├── 2024BigData_Paper.pdf
│   └── txstlogo.jpg
│
├── src/                      # Source code and slurm scripts
│   ├── preprocessing.py      # Data preprocessing scripts
│   ├── modeling.py           # Modeling scripts
│   ├── gradientModeling.py   # Gradient modeling
│   ├── modelingShap.py       # SHAP analysis
│   └── *.slurm               # SLURM job submission scripts
│
├── data/                     # Dataset results, dictionaries, and privacy disclaimer
│   ├── best_hyperparameters.csv
│   ├── Feature_Selection_Results_binaryEncode.csv
│   ├── Feature_Selection_Results_frequencyEncode.csv
│   ├── modeling_bl_results.csv
│   ├── modeling_fs results.xlsx
│   ├── modeling_balanced_results.csv
│   ├── modeling_unbalanced_results.csv
│   ├── OASIS_Description.xlsx
│   ├── oasis_columns.xlsx
│   └── README.md             # Data privacy notes
│   
│   (NOTE: Raw data is not shared since it is private. Access is subject to the CMS OASIS-E privacy statement and download access agreements.)
│
├── LICENSE
└── README.md
```

**Important Data Privacy Note:** The dataset used in this repository (`data/` directory) is not shared publicly. It contains private healthcare data, and access is governed by the **CMS OASIS-E privacy statement** and specific download access restrictions. Researchers must obtain their own access to the dataset through the appropriate CMS channels.

## Requirements

- Python >= 3.9  
- Recommended: create and activate a virtual environment (e.g., `venv`, `conda`).

Install dependencies:

```bash
pip install -r requirements.txt
```



## Citing

If you use this repository in your research, please cite the corresponding poster (update fields with the exact information from IEEE Big Data 2024):

```bibtex
@inproceedings{elizondo2024,
  author    = {Elizondo, Mirna},
  title     = {AI/ML Pipeline for Predicting Diabetic Readmissions From CMS OASIS},
  booktitle = {Proceedings of the 2024 IEEE International Conference on Big Data (BigData 2024)},
  year      = {2024},
  address   = {Washington, DC, USA},
  publisher = {IEEE},
  note      = {Poster},
}
```

## License
Apache-2.0

## Contact

For questions or collaboration inquiries, please contact:

- **Mirna Elizondo** – mirna.elizondo01@gmail.com