#!/bin/bash
set -e

echo ""
echo "========================================"
echo "  faststream — install"
echo "========================================"
echo ""

# --- Check CUDA ---
if ! command -v nvcc &> /dev/null; then
    echo "ERROR: nvcc not found. Please install CUDA toolkit first."
    echo "  https://developer.nvidia.com/cuda-downloads"
    exit 1
fi

CUDA_VERSION=$(nvcc --version | grep "release" | sed 's/.*release //' | sed 's/,.*//')
echo "CUDA version detected: $CUDA_VERSION"

# --- Check Python ---
if ! command -v python3 &> /dev/null; then
    echo "ERROR: python3 not found."
    exit 1
fi

PYTHON_VERSION=$(python3 --version)
echo "Python: $PYTHON_VERSION"

# --- Create venv ---
echo ""
echo "[1/5] Creating virtual environment..."
python3 -m venv venv
source venv/bin/activate

# --- Install PyTorch (CUDA 11.8 wheel works with CUDA 11.5+) ---
echo ""
echo "[2/5] Installing PyTorch (CUDA 11.8 wheel)..."
pip install --quiet torch torchvision torchaudio \
    --index-url https://download.pytorch.org/whl/cu118

# --- Install pybind11 ---
echo ""
echo "[3/5] Installing pybind11..."
pip install --quiet pybind11

# --- Build C++ server and client ---
echo ""
echo "[4/5] Building C++ server and client..."
make

# --- Build Python extension ---
echo ""
echo "[5/5] Building Python extension (faststream)..."
cd python
python3 setup.py build_ext --inplace 2>&1 | grep -v "^running\|UserWarning\|warnings.warn\|W0"
cd ..

# --- Set up library path in venv activate ---
TORCH_LIB=$(python3 -c "import torch, os; print(os.path.join(os.path.dirname(torch.__file__), 'lib'))")
PYTHON_DIR="$PWD/python"

# Add to venv activate so it's set automatically on every activation
echo "" >> venv/bin/activate
echo "# faststream — library paths" >> venv/bin/activate
echo "export LD_LIBRARY_PATH=$TORCH_LIB:\$LD_LIBRARY_PATH" >> venv/bin/activate
echo "export PYTHONPATH=$PYTHON_DIR:\$PYTHONPATH" >> venv/bin/activate

echo ""
echo "========================================"
echo "  Installation complete!"
echo "========================================"
echo ""
echo "To get started:"
echo ""
echo "  source venv/bin/activate"
echo ""
echo "  # Terminal 1 — start the server"
echo "  ./build/data_server"
echo ""
echo "  # Terminal 2 — run the test"
echo "  python3 test_stream.py"
echo ""