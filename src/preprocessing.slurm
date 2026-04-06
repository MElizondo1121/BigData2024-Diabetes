#!/bin/bash
#SBATCH --job-name=preprocessing
#SBATCH --partition=shared
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --nodes=1
#SBATCH --mem=240Gb
#SBATCH --time=14-00:00:00
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=m_e172@txstate.edu
#SBATCH --output=job_pre_output.txt
#SBATCH --error=job_pre_error.txt

echo ""
echo "Starting at `date`"
echo "Running on hosts: $SLURM_NODELIST"
echo "Running on $SLURM_NNODES nodes."
echo "Running on $SLURM_NPROCS processors."

# path to the correct directory
cd /home/m_e172/OASIS/techniqueFairness
echo "Current working directory is `pwd`"

# Execute the script
# Load the Python module
module load python39

# Create and activate a virtual environment
python -m venv myenv
source myenv/bin/activate

# Install required packages
pip install numpy pandas scikit-learn matplotlib
pip install seaborn pyspark category_encoders
python preprocessing_Subsets.py

deactivate
echo ""
echo "Program finished with exit code $? at: `date`"
echo ""
