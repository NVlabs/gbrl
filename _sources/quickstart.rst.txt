Quickstart
==========

Prerequisites
-------------

Use Python 3.9–3.13 in a fresh virtual environment. The examples run on CPU.
For the CartPole notebook you will also need Gymnasium.

Installation
------------

Install **one** package in the environment that will run your code. Both
packages provide the same ``gbrl`` import.

**CPU**

.. code-block:: bash

   python -m pip install gbrl

**NVIDIA GPU** (CUDA 11–13)

.. code-block:: bash

   python -m pip install gbrl-gpu

Check the installed version and device support from Python.

.. code-block:: python

   import gbrl
   from gbrl.common.utils import cuda_usable

   print("GBRL", gbrl.__version__)
   print("Built with CUDA", gbrl.cuda_available())
   print("CUDA ready", cuda_usable())

A CPU installation prints ``False`` for both CUDA checks. A CUDA build also
needs a GPU visible to PyTorch. If only the first CUDA check succeeds, use
``device="cpu"`` until the driver and PyTorch installation can access the GPU.
The :doc:`split_rl` examples require GBRL 1.2.0 or later.

Train your first model
----------------------

Fit ten small trees to a step function. Each row has one numeric feature.
The first four predictions should be close to zero and the last four close
to one.

.. literalinclude:: examples/first_model.py
   :language: python

:download:`Download first_model.py <examples/first_model.py>`

Next, try the :doc:`CartPole tutorial <tutorial>` or run a
:doc:`standalone policy update <examples>` without installing Gymnasium.

Source Compilation
==================

Prerequisites
-------------

Use a C++14 compiler with OpenMP, Python development headers and Git.
The Python build installs CMake and pybind11. For GPU builds install the
CUDA Toolkit including ``nvcc``. The default build looks for CUDA on Linux
and Windows and otherwise builds for CPU.

Platform-specific Dependencies
------------------------------

Linux
~~~~~

Install GCC or Clang with OpenMP. For a CUDA build, check that
``nvcc --version`` works. If needed, set ``CUDACXX`` to the full path to
``nvcc`` before installing.

macOS
~~~~~

Install the CPU toolchain and point CMake at Homebrew's LLVM and OpenMP.

.. code-block:: bash

   brew install llvm libomp
   export CC="$(brew --prefix llvm)/bin/clang"
   export CXX="$(brew --prefix llvm)/bin/clang++"
   export CMAKE_PREFIX_PATH="$(brew --prefix libomp):$(brew --prefix llvm)"

.. _cuda:

Windows
~~~~~~~

Use a Visual Studio Developer PowerShell with the C++ build tools.
For CUDA, install the toolkit with Visual Studio integration and check
that ``$env:CUDA_PATH`` points to the toolkit. To select its compiler
explicitly, set ``$env:CUDACXX = "$env:CUDA_PATH\\bin\\nvcc.exe"``.

Installation
------------

.. code-block:: bash

   git clone https://github.com/NVlabs/gbrl.git
   cd gbrl
   python -m pip install .

.. _environment-variables:

To force a CPU build, set ``CPU_ONLY=1`` in the environment before installing.
In PowerShell use ``$env:CPU_ONLY = "1"``. Run the installation check from
outside the source directory so the checkout does not shadow the installed package.

.. _graphviz-optional:

Optional: tree plotting with Graphviz
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

To enable ``model.plot_tree``, install the
`Graphviz <https://graphviz.org/download/>`__ development libraries and headers.
Set ``USE_GRAPHVIZ=1`` before installing. If CMake cannot find Graphviz, add its
installation prefix to ``CMAKE_PREFIX_PATH``. The build fails if you request
Graphviz and it cannot be found. You can use ``model.print_tree(0)`` without it.

.. code-block:: bash

   USE_GRAPHVIZ=1 python -m pip install .
