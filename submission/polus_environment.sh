export LC_ALL=C
source /polusfs/modules/anaconda/anaconda3-2023.03/etc/profile.d/conda.sh
conda activate "$HOME/.conda/envs/wave-cpp17"
export CXX="$CONDA_PREFIX/bin/powerpc64le-conda-linux-gnu-c++"
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
unset CPPFLAGS LDFLAGS CXXFLAGS OPENMP_FLAGS GOMP_CPU_AFFINITY OMP_THREAD_LIMIT
export OMP_DYNAMIC=FALSE OMP_PROC_BIND=close OMP_DISPLAY_AFFINITY=TRUE
