source source/scripts/polus/config.sh
source "$POLUS_CONDA_BASE/etc/profile.d/conda.sh"
conda activate "$POLUS_CONDA_ENV"
export CXX="$CONDA_PREFIX/bin/powerpc64le-conda-linux-gnu-c++"
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
source source/scripts/polus/mpi_env.sh
export LC_ALL=C PYTHONDONTWRITEBYTECODE=1
