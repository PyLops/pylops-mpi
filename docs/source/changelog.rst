.. _changelog:

Changelog
=========

Version 0.9.0
-------------

*Released on 04/12/2026*

* Reduced memory use and communication in :class:`pylops_mpi.DistributedArray`, :class:`pylops_mpi.StackedDistributedArray` and the :func:`pylops_mpi.optimization.cg`, :func:`pylops_mpi.optimization.cgls` solvers through in-place arithmetic and fused reductions.
* Use the `_allgather` helper everywhere, and handle `numbers.Number` in `_allgather`.
* Added the :class:`pylops_mpi.proximal.MPISimplex` proximal operator and operators to stack prox operators vertically.
* Made :class:`pylops_mpi.basicoperators.MPILaplacian` faster by skipping the weights when they are equal to 1.
* Made :class:`pylops_mpi.basicoperators.MPIBlockDiag`, :class:`pylops_mpi.basicoperators.MPIVStack` and the `reshaped` decorator faster and lighter on memory by avoiding extra copies
* Fixed `zx` computation in :class:`pylops_mpi.proximal.optimization.PrimalDual._print_setup` method
* Fixed :func:`pylops_mpi.optimization.cgls` damping coefficient
* Fixed NCCL communication of booleans by casting to `uint8` and back to `bool`.

Version 0.8.0
-------------

*Released on 21/10/2026*

* Added :class:`pylops_mpi.proximal.proximal.MPIL21` proximal operator.
* Added :func:`pylops_mpi.proximal.optimization.PrimalDual` solver.
* Added precomposition and postcomposition to :class:`pylops_mpi.proximal.MPIProxOperator`.
* Fixed DeprecationWarning from `float()` on `norm` and `dot` results by returning true scalars
* Fixed the import of PyProximal’s `_x0z0_init` to work with both before and after v0.13.0 releases.

Version 0.7.0
-------------

*Released on 13/08/2026*

* Introduced `dims` and `dimsd` as parameters in :class:`pylops_mpi.MPILinearOperator` and :class:`pylops_mpi.MPIStackedLinearOperator`.
* Added `dims` and `dimsd` to all the MPI Operators.
* Added support for nested :class:`pylops_mpi.StackedDistributedArray` and basic operations on them.
* Added support for separable proximal operators through :class:`pylops_mpi.proximal.MPIProxOperator` wrappers.
* Implemented the distributed :class:`pylops_mpi.proximal.proximal.MPIL2` proximal operator using distributed stacking and solvers.
* Added distributed :func:`pylops_mpi.proximal.optimization.ProximalGradient` and :func:`pylops_mpi.proximal.optimization.ADMML2` solvers.
* Added `local_array` as a new parameter to :class:`pylops_mpi.DistributedArray`.

Version 0.6.1
-------------

*Released on: 23/05/2026*

* Fixed import error in :mod:`pylops_mpi.optimization.cls_sparsity` and :mod:`pylops_mpi.optimization.sparsity`.

Version 0.6.0
-------------

*Released on: 29/04/2026*

* Introduced :func:`pylops_mpi.optimization.eigs.power_iteration` to estimate the maximum eigenvalue.
* Added :func:`pylops_mpi.optimization.sparsity.ista` and the corresponding :class:`pylops_mpi.optimization.cls_sparsity.ISTA` class, an iterative shrinkage-thresholding algorithm.
* Added :func:`pylops_mpi.optimization.sparsity.fista` and the corresponding :class:`pylops_mpi.optimization.cls_sparsity.FISTA` class, a fast variant of ISTA.
* Included tutorial: "Reflectivity Inversion - 3D", with separate implementations for base, CuPy, and NCCL.
* Added `empty_like` function to :class:`pylops_mpi.DistributedArray` and :class:`pylops_mpi.StackedDistributedArray`.
* Introduced a `vdot` parameter in the `dot` method of :class:`pylops_mpi.DistributedArray` and :class:`pylops_mpi.StackedDistributedArray` to support vector dot products.

Version 0.5.0
-------------

*Released on: 28/03/2026*

* Performed fixes to support `numpy>=2.4`.
* Added `redistribute` function to :class:`pylops_mpi.DistributedArray`.
* Introduced MPI_Allgatherv in :func:`pylops_mpi.utils._mpi.mpi_allgather` for variable sized arrays.
* Modified :func:`pylops_mpi.DistributedArray.norm` to correctly handle cases where distributed axis
  differs from norm axis.


Version 0.4.0
-------------

*Released on: 08/03/2026*

* Added :class:`pylops_mpi.Distributed.DistributedMixIn` class with
  communicator-agnostic calls to communication methods.
* Added :mod:`pylops_mpi.utils._mpi` with implementations of MPI
  communication methods.
* Added `kind="summa"` implementation in 
  :class:`pylops_mpi.basicoperators.MPIMatrixMult` operator.
* Added `kind` paramter to all operators in :class:`pylops_mpi.basicoperators.MPILaplacian`
* Added `cp.cuda.Device().synchronize()` before any MPI call when using
  Cuda-Aware MPI.
* Modified :func:`pylops_mpi.utils._nccl.initialize_nccl_comm` to 
  handle nodes with more GPUs than ranks
* Fixed bug in :func:`pylops_mpi.DistributedArray.__neg__` by
  explicitely passing `base_comm_nccl` during internal creation 
  of distributed array 


Version 0.3.0
-------------

*Released on: 05/08/2025*

* Added :class:`pylops_mpi.basicoperators.MPIMatrixMult` operator.
* Added NCCL support to all operators in :mod:`pylops_mpi.basicoperators`,
  and  :mod:`pylops_mpi.signalprocessing`.
* Added ``base_comm_nccl`` in constructor of :class:`pylops_mpi.DistributedArray`,
  to enable NCCL communication backend.
* Added :class:`pylops_mpi.utils.benchmark` subpackage providing methods
  to decorate and mark functions / class methods to measure their execution 
  time.
* Added :class:`pylops_mpi.utils._nccl` subpackage implementing methods
  for NCCL communication backend.
* Added :class:`pylops_mpi.utils.deps` subpackage to safely import ``nccl``
* Fixed partition in the creation of the output distributed array in 
  :class:`pylops_mpi.signalprocessing.MPIFredholm1`.
  

Version 0.2.0
-------------

*Released on: 16/12/2024*

* Added support for using CuPy arrays with PyLops-MPI.
* Introduced the :class:`pylops_mpi.signalprocessing.MPIFredholm1` and :class:`pylops_mpi.waveeqprocessing.MPIMDC` operators.
* Allowed the ``UNSAFE_BROADCAST`` partition to give users an option to handle overflow in broadcast scenarios.
* Added a dottest function to perform dot tests on PyLops-MPI operators.
* Created a tutorial for Multi-Dimensional Deconvolution (MDD).


Version 0.1.0
-------------

*Released on: 13/04/2024*

* Adapted :func:`pylops_mpi.optimization.basic.cg` and :func:`pylops_mpi.optimization.basic.cgls` to handle :class:`pylops_mpi.StackedDistributedArray`.
* Added :class:`pylops_mpi.basicoperators.MPIGradient` operator.
* Added :class:`pylops_mpi.MPIStackedLinearOperator`, :class:`pylops_mpi.basicoperators.MPIStackedBlockDiag`, and :class:`pylops_mpi.basicoperators.MPIStackedVStack` operators.
* Added :class:`pylops_mpi.StackedDistributedArray`.


Version 0.0.1
-------------

*Released on: 28/08/2023*

* First official release of PyLops-MPI
