#!/bin/bash
#SBATCH --job-name=FEP_main

#SBATCH --partition=long
## gpuceib, gpu, bigmem, fast, long

#SBATCH --cpus-per-task=32
#SBATCH --mem=100G

#SBATCH --output=log/fep_main.out
#SBATCH --error=log/fep_main.err

##SBATCH --gres=gpu:0

module load Python/3.11.5-GCCcore-11.2.0
export PYTHONPATH="/home/jmsaborit/.local/bin:$PYTHONPATH"
export PATH="/home/jmsaborit/.local/bin:$PATH"
python -m pip install scienceplots scikit-optimize
mkdir -p log results

export SMTP_USER="josator2@gmail.com"
export SMTP_PASS="kbqk lcih rgdh uhxu"

# Prueba 1 — Modelo principal (sex dropeado automáticamente, métricas estratificadas en retrain)
python -u notify.py \
    --subject "Radiomics FEP — Prueba 1 (modelo principal + stratified metrics)" \
    --run "python -u 1_train_and_evaluate.py \
        --csv data/df_features_combat_sex.tsv \
        --calculate_differences \
        --fine_tune_best_model \
        --results_base results_parallel_main \
        -v"
