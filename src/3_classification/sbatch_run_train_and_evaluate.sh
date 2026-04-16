#!/bin/bash
#SBATCH --job-name=RadSexDiff

#SBATCH --partition=long 
## gpuceib, gpu, bigmem, fast, long

#SBATCH --cpus-per-task=32 # 32 max de CPU fisica salvo en BIGMEM
#SBATCH --mem=100G

#SBATCH --output=log/radiomics_sex_diff.out   # salida estándar
#SBATCH --error=log/radiomics_sex_diff.err    # salida de errores

##SBATCH --gres=gpu:0

module load Python/3.11.5-GCCcore-11.2.0
export PYTHONPATH="/home/jmsaborit/.local/bin:$PYTHONPATH"
export PATH="/home/jmsaborit/.local/bin:$PATH"
python -m pip install scienceplots scikit-optimize
# python -m pip install lime shap statsmodels seaborn joblib
mkdir -p log results

export SMTP_USER="josator2@gmail.com"
export SMTP_PASS="kbqk lcih rgdh uhxu"

# python -u notify.py \
#     --subject "Radiomics FEP — clasificación sex diff" \
#     --run "python -u 1_train_and_evaluate.py \
#         --csv data/df_features_combat_sex.tsv \
#         --calculate_differences \
#         --fine_tune_best_model \
#         --results_base results_parallel_sex \
#         -v"

python -u notify.py \
    --subject "Radiomics FEP — train+retrain (sex forced as covariate)" \
    --run "python -u 1_train_and_evaluate.py \
        --csv data/df_features_combat_sex.tsv \
        --calculate_differences \
        --fine_tune_best_model \
        --results_base results_parallel_sex_forced \
        --force_features sex \
        -v"
