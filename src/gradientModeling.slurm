#!/bin/bash
#SBATCH --job-name=gradientModeling
#SBATCH --partition=shared
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --nodes=1
#SBATCH --mem=240Gb
#SBATCH --time=14-00:00:00
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=m_e172@txstate.edu
#SBATCH --output=job_modeling_output2.txt
#SBATCH --error=job_modeling_error2.txt

echo ""
echo "Starting at `date`"
echo "Running on hosts: $SLURM_NODELIST"
echo "Running on $SLURM_NNODES nodes."
echo "Running on $SLURM_NPROCS processors."

# path to the correct directory
cd /home/m_e172/OASIS/
echo "Current working directory is `pwd`"

# Execute the script
# Load the Python module
module load python39

# Create and activate a virtual environment
python -m venv myenv
source myenv/bin/activate

# Install required packages
pip install pandas scikit-learn matplotlib imblearn catboost lightgbm xgboost
pip install numpy==1.23
pip install shap
python gradientModeling.py

deactivate
echo ""
echo "Program finished with exit code $? at: `date`"
echo ""
