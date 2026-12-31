"""Test proximal solvers
    Designed to run with n processes
    $ mpiexec -n 10 pytest test_proxsolver.py --with-mpi
"""
import os

if int(os.environ.get("TEST_CUPY_PYLOPS", 0)):
    import cupy as np
    from cupy.testing import assert_allclose

    backend = "cupy"
else:
    import numpy as np
    from numpy.testing import assert_allclose

    backend = "numpy"
import pylops
import pytest
from mpi4py import MPI
from pylops import BlockDiag, MatrixMult
from pyproximal import L1, L2
from pyproximal.optimization.primal import ADMML2, ProximalGradient
from pyproximal.optimization.primaldual import PrimalDual

from pylops_mpi import DistributedArray, Partition, StackedDistributedArray
from pylops_mpi.basicoperators import MPIBlockDiag, MPIStackedBlockDiag, MPIVStack
from pylops_mpi.proximal import MPIL2, MPIProxOperator
from pylops_mpi.proximal.optimization.primal import ADMML2 as MPIADMML2
from pylops_mpi.proximal.optimization.primal import (
    ProximalGradient as MPIProximalGradient,
)
from pylops_mpi.proximal.optimization.primaldual import PrimalDual as MPIPrimalDual

comm = MPI.COMM_WORLD
rank = comm.Get_rank()
size = comm.Get_size()
if backend == "cupy":
    device_id = rank % np.cuda.runtime.getDeviceCount()
    np.cuda.Device(device_id).use()

par1 = {
    "ny": 11,
    "nx": 11,
    "imag": 0,
    "x0": False,
    "dtype": "float64",
}  # square real, zero initial guess
par2 = {
    "ny": 11,
    "nx": 11,
    "imag": 0,
    "x0": True,
    "dtype": "float64",
}  # square real, non-zero initial guess
par3 = {
    "ny": 31,
    "nx": 11,
    "imag": 0,
    "x0": False,
    "dtype": "float64",
}  # overdetermined real, zero initial guess
par4 = {
    "ny": 31,
    "nx": 11,
    "imag": 0,
    "x0": True,
    "dtype": "float64",
}  # overdetermined real, non-zero initial guess
par1j = {
    "ny": 11,
    "nx": 11,
    "imag": 1j,
    "x0": False,
    "dtype": "complex128",
}  # square complex, zero initial guess
par2j = {
    "ny": 11,
    "nx": 11,
    "imag": 1j,
    "x0": True,
    "dtype": "complex128",
}  # square complex, non-zero initial guess
par3j = {
    "ny": 31,
    "nx": 11,
    "imag": 1j,
    "x0": False,
    "dtype": "complex128",
}  # overdetermined complex, zero initial guess
par4j = {
    "ny": 31,
    "nx": 11,
    "imag": 1j,
    "x0": True,
    "dtype": "complex128",
}  # overdetermined complex, non-zero initial guess


@pytest.mark.mpi(min_size=2)
@pytest.mark.parametrize("partition", [Partition.BROADCAST, Partition.SCATTER])
@pytest.mark.parametrize("tau,beta", [(None, 0.5), (2.0, 0.25)])
@pytest.mark.parametrize("acceleration,eta", [(None, 1.0), ("fista", 0.75)])
def test_proximalgradient_backtracking(partition, tau, beta, acceleration, eta):
    """Compare adaptive steps against serial for rank-dependent curvature."""
    A = np.diag(np.array([2.0 + rank, 3.0 + rank]))
    As = comm.allgather(A)
    if partition == Partition.BROADCAST:
        op = MPIVStack([MatrixMult(A)])
        serial_op = MatrixMult(np.vstack(As))
        nx = 2
    else:
        op = MPIBlockDiag([MatrixMult(A)])
        serial_op = BlockDiag([MatrixMult(a) for a in As])
        nx = 2 * size
    truth = DistributedArray(nx, partition=partition, engine=backend)
    truth[:] = np.array([1.0, -2.0])
    truth_global = truth.asarray()
    x0 = truth.copy()
    x0[:] = 0.0
    data = op @ truth
    proxf = MPIL2(Op=op, b=data, x0=x0)
    proxg = MPIProxOperator(L1(sigma=0.1))
    fserial = L2(Op=serial_op, b=serial_op @ truth_global)
    gserial = L1(sigma=0.1)
    niter = 8
    epsg = np.linspace(0.5, 1.0, niter)
    distributed_history = []
    serial_history = []
    x = MPIProximalGradient(
        proxf,
        proxg,
        x0,
        tau=tau,
        backtracking=tau is not None,
        beta=beta,
        acceleration=acceleration,
        eta=eta,
        niter=niter,
        epsg=epsg,
        callback=lambda x: distributed_history.append(x.asarray().copy()),
    )
    expected = ProximalGradient(
        fserial,
        gserial,
        np.zeros_like(truth_global),
        tau=tau,
        backtracking=tau is not None,
        beta=beta,
        acceleration=acceleration,
        eta=eta,
        niter=niter,
        epsg=epsg,
        callback=lambda x: serial_history.append(x.copy()),
    )
    assert isinstance(x, DistributedArray)
    assert_allclose(x.asarray(), expected, atol=1e-7, rtol=1e-5)
    assert_allclose(
        np.stack(distributed_history), np.stack(serial_history), atol=1e-7, rtol=1e-5
    )
    assert proxf(x) + proxg(x) < proxf(x0) + proxg(x0)


@pytest.mark.mpi(min_size=2)
@pytest.mark.parametrize("partition", [Partition.BROADCAST, Partition.SCATTER])
def test_proximalgradient_backtracking_complex_stacked(partition):
    """The majorant uses the real Hermitian product for complex models."""
    nx = 2 if partition == Partition.BROADCAST else 2 * size
    data = [
        DistributedArray(nx, partition=partition, dtype="complex128", engine=backend)
        for _ in range(2)
    ]
    data[0][:] = np.array([1.0 + 2.0j, -2.0j])
    data[1][:] = np.array([-2.0 + 1.0j, 3.0j])
    b = StackedDistributedArray(data)
    x0 = b.copy()
    for part in x0.distarrays:
        part[:] = 0
    proxf = MPIL2(b=b, sigma=12.0)
    proxg = MPIProxOperator(L1(sigma=0.1))
    x = MPIProximalGradient(proxf, proxg, x0, niter=1)
    # The first acceptable tau is 1/16 (strictly below 1/12). The
    # step is soft thresholding of 12/16 times the data.
    expected = L1(sigma=0.1).prox(0.75 * b.asarray(), 1.0 / 16.0)
    assert isinstance(x, StackedDistributedArray)
    assert_allclose(x.asarray(), expected, rtol=1e-10, atol=1e-10)


@pytest.mark.mpi(min_size=2)
def test_proximalgradient_backtracking_rejects_exhausted_trials():
    """A rejected step must not be returned when the trial budget runs out."""
    data = DistributedArray(size, partition=Partition.SCATTER, engine=backend)
    data[:] = 1.0
    x0 = data.copy()
    x0[:] = 0.0
    proxf = MPIL2(b=data, sigma=16.0)
    proxg = MPIProxOperator(L1(sigma=0.1))
    with pytest.raises(RuntimeError, match="Backtracking failed"):
        MPIProximalGradient(proxf, proxg, x0, niter=1, niterback=1)


@pytest.mark.mpi(min_size=2)
@pytest.mark.parametrize(
    "par", [(par1), (par1j), (par2), (par2j), (par3), (par3j), (par4), (par4j)]
)
def test_proximalgradient_broadcast(par):
    """ProximalGradient with broabcasted model"""
    np.random.seed(rank)

    A = np.random.normal(0, 1, (par["ny"], par["nx"])) + par["imag"] * np.random.normal(
        0, 1, (par["ny"], par["nx"])
    )
    AVStack_MPI = MPIVStack(
        ops=[
            pylops.MatrixMult(A, dtype=par["dtype"]),
        ]
    )

    x = DistributedArray(
        global_shape=par["nx"],
        dtype=par["dtype"],
        partition=Partition.BROADCAST,
        engine=backend,
    )
    x[:] = np.random.normal(1, 10, par["nx"]) + par["imag"] * np.random.normal(
        10, 10, par["nx"]
    )
    x_global = x.asarray()
    if par["x0"]:
        x0 = DistributedArray(
            global_shape=par["nx"],
            dtype=par["dtype"],
            partition=Partition.BROADCAST,
            engine=backend,
        )
        x0[:] = np.random.normal(1, 10, par["nx"]) + par["imag"] * np.random.normal(
            10, 10, par["nx"]
        )
        x0_global = x0.asarray()
    else:
        # Set TO 0s if x0 = False
        x0 = DistributedArray(
            global_shape=par["nx"],
            dtype=par["dtype"],
            partition=Partition.BROADCAST,
            engine=backend,
        )
        x0[:] = 0
        x0_global = x0.asarray()

    y = AVStack_MPI * x

    # L2 prox
    l2d = MPIL2(Op=AVStack_MPI, b=y, x0=x0)

    # L1 prox
    l1 = L1(sigma=1e-1)
    l1d = MPIProxOperator(l1)

    # tau is passed as float32 because PyProximal cast it to
    # float32 internally: this ensures the serial and MPI solvers use the
    # exact same step size (and hence match within tolerance)
    xinv = MPIProximalGradient(
        l2d, l1d, x0=x0, tau=np.float32(1e-3), niter=50, show=True
    )
    assert isinstance(xinv, DistributedArray)
    xinv_array = xinv.asarray()

    As = np.vstack(comm.allgather(A))
    if rank == 0:
        AVStack = MatrixMult(As, dtype=par["dtype"])
        if par["x0"]:
            x0 = x0_global
        else:
            x0 = np.zeros(par["nx"], dtype=par["dtype"])
        y1 = AVStack * x_global

        l2local = L2(Op=AVStack, b=y1, x0=x0)
        l1local = L1(sigma=1e-1)

        xinv1 = ProximalGradient(
            l2local, l1local, x0=x0, tau=np.float32(1e-3), niter=50, show=False
        )
        assert_allclose(xinv_array, xinv1, rtol=1e-5, atol=1e-10)


@pytest.mark.mpi(min_size=2)
@pytest.mark.parametrize(
    "par", [(par1), (par1j), (par2), (par2j), (par3), (par3j), (par4), (par4j)]
)
def test_proximalgradient_stacked_broadcast(par):
    """ProximalGradient with stacked broadcasted model"""
    np.random.seed(rank)

    # two blocks, each a vertical stack with one matrix per rank
    As = [
        np.random.normal(0, 1, (par["ny"], par["nx"]))
        + par["imag"] * np.random.normal(0, 1, (par["ny"], par["nx"]))
        for _ in range(2)
    ]
    AVStack_MPI = MPIStackedBlockDiag(
        ops=[MPIVStack(ops=[pylops.MatrixMult(A, dtype=par["dtype"])]) for A in As]
    )

    def _make_array(fill):
        arrs = []
        for _ in range(2):
            arr = DistributedArray(
                global_shape=par["nx"],
                dtype=par["dtype"],
                partition=Partition.BROADCAST,
                engine=backend,
            )
            if fill:
                arr[:] = np.random.normal(1, 10, par["nx"]) + par[
                    "imag"
                ] * np.random.normal(10, 10, par["nx"])
            else:
                arr[:] = 0
            arrs.append(arr)
        return StackedDistributedArray(arrs)

    x = _make_array(True)
    x_global = x.asarray()
    # x0 set to 0s if par["x0"] is False
    x0 = _make_array(par["x0"])
    x0_global = x0.asarray()

    y = AVStack_MPI * x

    # L2 prox
    l2d = MPIL2(Op=AVStack_MPI, b=y, x0=x0)

    # L1 prox
    l1 = L1(sigma=1e-1)
    l1d = MPIProxOperator(l1)

    xinv = MPIProximalGradient(
        l2d, l1d, x0=x0, tau=np.float32(1e-3), niter=50, show=True
    )
    assert isinstance(xinv, StackedDistributedArray)
    xinv_array = xinv.asarray()

    As_all = [np.vstack(comm.allgather(A)) for A in As]
    if rank == 0:
        AVStack = BlockDiag([MatrixMult(A, dtype=par["dtype"]) for A in As_all])
        y1 = AVStack * x_global

        l2local = L2(Op=AVStack, b=y1, x0=x0_global)
        l1local = L1(sigma=1e-1)

        xinv1 = ProximalGradient(
            l2local, l1local, x0=x0_global, tau=np.float32(1e-3), niter=50, show=False
        )
        assert_allclose(xinv_array, xinv1, rtol=1e-5, atol=1e-10)


@pytest.mark.mpi(min_size=2)
@pytest.mark.parametrize(
    "par", [(par1), (par1j), (par2), (par2j), (par3), (par3j), (par4), (par4j)]
)
def test_proximalgradient_scatter(par):
    """ProximalGradient with scattered model"""
    np.random.seed(rank)

    A = np.random.normal(0, 1, (par["ny"], par["nx"])) + par["imag"] * np.random.normal(
        0, 1, (par["ny"], par["nx"])
    )
    ABDiag_MPI = MPIBlockDiag(
        ops=[
            pylops.MatrixMult(A, dtype=par["dtype"]),
        ]
    )

    x = DistributedArray(
        global_shape=par["nx"] * size,
        dtype=par["dtype"],
        partition=Partition.SCATTER,
        engine=backend,
    )
    x[:] = np.random.normal(1, 10, par["nx"]) + par["imag"] * np.random.normal(
        10, 10, par["nx"]
    )
    x_global = x.asarray()
    if par["x0"]:
        x0 = DistributedArray(
            global_shape=par["nx"] * size,
            dtype=par["dtype"],
            partition=Partition.SCATTER,
            engine=backend,
        )
        x0[:] = np.random.normal(1, 10, par["nx"]) + par["imag"] * np.random.normal(
            10, 10, par["nx"]
        )
        x0_global = x0.asarray()
    else:
        # Set TO 0s if x0 = False
        x0 = DistributedArray(
            global_shape=par["nx"] * size,
            dtype=par["dtype"],
            partition=Partition.SCATTER,
            engine=backend,
        )
        x0[:] = 0
        x0_global = x0.asarray()

    y = ABDiag_MPI * x

    # L2 prox
    l2d = MPIL2(Op=ABDiag_MPI, b=y, x0=x0)

    # L1 prox
    l1 = L1(sigma=1e-1)
    l1d = MPIProxOperator(l1)

    xinv = MPIProximalGradient(
        l2d, l1d, x0=x0, tau=np.float32(1e-3), niter=50, show=True
    )
    assert isinstance(xinv, DistributedArray)
    xinv_array = xinv.asarray()

    As = comm.allgather(A)
    if rank == 0:
        ABDiag = BlockDiag([MatrixMult(A, dtype=par["dtype"]) for A in As])
        if par["x0"]:
            x0 = x0_global
        else:
            x0 = np.zeros(par["nx"] * size, dtype=par["dtype"])
        y1 = ABDiag * x_global

        l2local = L2(Op=ABDiag, b=y1, x0=x0)
        l1local = L1(sigma=1e-1)

        xinv1 = ProximalGradient(
            l2local, l1local, x0=x0, tau=np.float32(1e-3), niter=50, show=False
        )
        assert_allclose(xinv_array, xinv1, rtol=1e-5, atol=1e-10)


@pytest.mark.mpi(min_size=2)
@pytest.mark.parametrize(
    "par", [(par1), (par1j), (par2), (par2j), (par3), (par3j), (par4), (par4j)]
)
def test_proximalgradient_stacked(par):
    """ProximalGradient with stacked scattered model"""
    np.random.seed(rank)

    def _make_array(fill):
        arrs = []
        for _ in range(2):
            arr = DistributedArray(
                global_shape=par["nx"] * size,
                dtype=par["dtype"],
                partition=Partition.SCATTER,
                engine=backend,
            )
            if fill:
                arr[:] = np.random.normal(1, 10, par["nx"]) + par[
                    "imag"
                ] * np.random.normal(10, 10, par["nx"])
            else:
                arr[:] = 0
            arrs.append(arr)
        return StackedDistributedArray(arrs)

    # Two blocks, each a block-diagonal operator with one matrix per rank
    As = [
        np.random.normal(0, 1, (par["ny"], par["nx"]))
        + par["imag"] * np.random.normal(0, 1, (par["ny"], par["nx"]))
        for _ in range(2)
    ]
    ABDiag_MPI = MPIStackedBlockDiag(
        ops=[MPIBlockDiag(ops=[pylops.MatrixMult(A, dtype=par["dtype"])]) for A in As]
    )

    x = _make_array(True)
    x_global = x.asarray()
    # x0 set to 0s if par["x0"] is False
    x0 = _make_array(par["x0"])
    x0_global = x0.asarray()

    y = ABDiag_MPI * x

    # L2 prox
    l2d = MPIL2(Op=ABDiag_MPI, b=y, x0=x0)

    # L1 prox
    l1 = L1(sigma=1e-1)
    l1d = MPIProxOperator(l1)

    xinv = MPIProximalGradient(
        l2d, l1d, x0=x0, tau=np.float32(1e-3), niter=50, show=True
    )
    assert isinstance(xinv, StackedDistributedArray)
    xinv_array = xinv.asarray()

    As_all = [comm.allgather(A) for A in As]
    if rank == 0:
        # Stacked asarray concatenates block 1 (all ranks) then block 2
        ABDiag = BlockDiag(
            [MatrixMult(A, dtype=par["dtype"]) for As_blk in As_all for A in As_blk]
        )
        y1 = ABDiag * x_global

        l2local = L2(Op=ABDiag, b=y1, x0=x0_global)
        l1local = L1(sigma=1e-1)

        xinv1 = ProximalGradient(
            l2local, l1local, x0=x0_global, tau=np.float32(1e-3), niter=50, show=False
        )
        assert_allclose(xinv_array, xinv1, rtol=1e-5, atol=1e-10)


@pytest.mark.mpi(min_size=2)
@pytest.mark.parametrize(
    "par", [(par1), (par1j), (par2), (par2j), (par3), (par3j), (par4), (par4j)]
)
def test_admml2_scatter(par):
    """ADMML2 with scattered model"""
    np.random.seed(rank)

    A = np.random.normal(0, 1, (par["ny"], par["nx"])) + par["imag"] * np.random.normal(
        0, 1, (par["ny"], par["nx"])
    )
    ABDiag_MPI = MPIBlockDiag(
        ops=[
            pylops.MatrixMult(A, dtype=par["dtype"]),
        ]
    )

    x = DistributedArray(
        global_shape=par["nx"] * size,
        dtype=par["dtype"],
        partition=Partition.SCATTER,
        engine=backend,
    )
    x[:] = np.random.normal(1, 10, par["nx"]) + par["imag"] * np.random.normal(
        10, 10, par["nx"]
    )
    x_global = x.asarray()
    if par["x0"]:
        x0 = DistributedArray(
            global_shape=par["nx"] * size,
            dtype=par["dtype"],
            partition=Partition.SCATTER,
            engine=backend,
        )
        x0[:] = np.random.normal(1, 10, par["nx"]) + par["imag"] * np.random.normal(
            10, 10, par["nx"]
        )
        x0_global = x0.asarray()
    else:
        # Set to 0s if x0 = False
        x0 = DistributedArray(
            global_shape=par["nx"] * size,
            dtype=par["dtype"],
            partition=Partition.SCATTER,
            engine=backend,
        )
        x0[:] = 0
        x0_global = x0.asarray()

    y = ABDiag_MPI * x

    # Regularizer (just make identity to solve the same problem
    # as ProximalGradient)
    Iopd = MPIBlockDiag(
        ops=[
            pylops.Identity(par["nx"], dtype=par["dtype"]),
        ]
    )

    # L1 prox
    l1 = L1(sigma=1e-1)
    l1d = MPIProxOperator(l1)

    xinv = MPIADMML2(l1d, ABDiag_MPI, y, Iopd, x0=x0, tau=1e-3, niter=50, show=True)[0]
    assert isinstance(xinv, DistributedArray)
    xinv_array = xinv.asarray()

    As = comm.allgather(A)
    if rank == 0:
        ABDiag = BlockDiag([MatrixMult(A, dtype=par["dtype"]) for A in As])
        if par["x0"]:
            x0 = x0_global
        else:
            x0 = np.zeros(par["nx"] * size, dtype=par["dtype"])
        y1 = ABDiag * x_global

        Iop = pylops.Identity(par["nx"] * size, dtype=par["dtype"])
        l1local = L1(sigma=1e-1)

        # Use the pylops engine (cgls) in the serial version to match the
        # solver used internally in the distributed version of ADMML2
        xinv1 = ADMML2(
            l1local,
            ABDiag,
            y1,
            Iop,
            x0=x0,
            tau=1e-3,
            niter=50,
            show=False,
            engine="pylops",
        )[0]

        assert_allclose(xinv_array, xinv1, rtol=1e-8, atol=1e-10)


# Tests with complex numbers currently fail due to tau being casted to complex
# in PyProximal.
# Tests in CuPy model currently failing due to BlockDiag not being allowed to
# be scaled by a 1-element array (which is how tau/mu are provided)
#
# Will be both fixed in next release of PyProximal
@pytest.mark.skipif(
    int(os.environ.get("TEST_CUPY_PYLOPS", 0)) == 1, reason="Not CuPy enabled"
)
@pytest.mark.mpi(min_size=2)
@pytest.mark.parametrize(
    "par",
    [
        (par1),
        (par2),
        (par3),
        (par4),
    ],
)
def test_primaldual_scatter(par):
    """PrimalDual with scattered model"""
    np.random.seed(rank)

    A = np.random.normal(0, 1, (par["ny"], par["nx"])) + par["imag"] * np.random.normal(
        0, 1, (par["ny"], par["nx"])
    )
    if par["ny"] == par["nx"]:
        # Make square operator well-conditioned (diagonally dominant), so that
        # CGLS converges quickly and distributed/serial results are not
        # sensitive to round-off
        A = A + 3.0 * np.sqrt(par["nx"]) * np.eye(par["nx"])
    ABDiag_MPI = MPIBlockDiag(
        ops=[
            pylops.MatrixMult(A, dtype=par["dtype"]),
        ]
    )

    x = DistributedArray(
        global_shape=par["nx"] * size,
        dtype=par["dtype"],
        partition=Partition.SCATTER,
        engine=backend,
    )
    x[:] = np.random.normal(1, 10, par["nx"]) + par["imag"] * np.random.normal(
        10, 10, par["nx"]
    )
    x_global = x.asarray()
    if par["x0"]:
        x0 = DistributedArray(
            global_shape=par["nx"] * size,
            dtype=par["dtype"],
            partition=Partition.SCATTER,
            engine=backend,
        )
        x0[:] = np.random.normal(1, 10, par["nx"]) + par["imag"] * np.random.normal(
            10, 10, par["nx"]
        )
    else:
        # Set to 0s if x0 = False
        x0 = DistributedArray(
            global_shape=par["nx"] * size,
            dtype=par["dtype"],
            partition=Partition.SCATTER,
            engine=backend,
        )
        x0[:] = 0
    x0_global = x0.asarray()

    y = ABDiag_MPI * x

    # L2 prox
    l2d = MPIL2(Op=ABDiag_MPI, b=y, x0=x0, solver="cgls")

    # Regularizer (just make identity to solve the same problem
    # as ProximalGradient)
    Iopd = MPIBlockDiag(
        ops=[
            pylops.Identity(par["nx"], dtype=par["dtype"]),
        ]
    )

    # L1 prox
    l1 = L1(sigma=1e-1)
    l1d = MPIProxOperator(l1)

    y0 = Iopd * x0
    xinv = MPIPrimalDual(
        l2d, l1d, Iopd, x0=x0, y0=y0, tau=0.99, mu=0.99, niter=50, show=True
    )
    assert isinstance(xinv, DistributedArray)
    xinv_array = xinv.asarray()

    As = comm.allgather(A)
    if rank == 0:
        ABDiag = BlockDiag([MatrixMult(A, dtype=par["dtype"]) for A in As])
        if par["x0"]:
            x0 = x0_global
        else:
            x0 = np.zeros(par["nx"] * size, dtype=par["dtype"])
        y1 = ABDiag * x_global

        l2local = L2(Op=ABDiag, b=y1, x0=x0, sigma=1.0, solver="cgls")

        Iop = pylops.Identity(par["nx"] * size, dtype=par["dtype"])
        l1local = L1(sigma=1e-1)

        y0 = Iop * x0_global
        xinv1 = PrimalDual(
            l2local,
            l1local,
            Iop,
            x0=x0,
            y0=y0,
            tau=0.99,
            mu=0.99,
            niter=50,
            show=False,
        )
        assert_allclose(xinv_array, xinv1, rtol=1e-6, atol=1e-10)


@pytest.mark.skipif(
    int(os.environ.get("TEST_CUPY_PYLOPS", 0)) == 1, reason="Not CuPy enabled"
)
@pytest.mark.mpi(min_size=2)
@pytest.mark.parametrize(
    "par",
    [
        (par1),
        (par2),
        (par3),
        (par4),
    ],
)
def test_primaldual_stacked(par):
    """PrimalDual with stacked scattered model (L2 prox without Op)"""
    np.random.seed(rank)

    def _make_array(fill):
        arrs = []
        for _ in range(2):
            arr = DistributedArray(
                global_shape=par["nx"] * size,
                dtype=par["dtype"],
                partition=Partition.SCATTER,
                engine=backend,
            )
            if fill:
                arr[:] = np.random.normal(1, 10, par["nx"]) + par[
                    "imag"
                ] * np.random.normal(10, 10, par["nx"])
            else:
                arr[:] = 0
            arrs.append(arr)
        return StackedDistributedArray(arrs)

    # Data vector (L2 prox is applied without an operator, so b plays the
    # role of the data) and initial guess (zeros if par["x0"] is False)
    b = _make_array(True)
    b_global = b.asarray()
    x0 = _make_array(par["x0"])
    x0_global = x0.asarray()

    # L2 prox
    l2d = MPIL2(b=b, sigma=1.0)

    # Regularizer (identity)
    Iopd = MPIStackedBlockDiag(
        ops=[
            MPIBlockDiag(ops=[pylops.Identity(par["nx"], dtype=par["dtype"])])
            for _ in range(2)
        ]
    )

    # L1 prox
    l1 = L1(sigma=1e-1)
    l1d = MPIProxOperator(l1)

    y0 = Iopd * x0
    xinv = MPIPrimalDual(
        l2d, l1d, Iopd, x0=x0, y0=y0, tau=0.99, mu=0.99, niter=50, show=True
    )
    assert isinstance(xinv, StackedDistributedArray)
    xinv_array = xinv.asarray()

    if rank == 0:
        l2local = L2(b=b_global, sigma=1.0)
        Iop = pylops.Identity(2 * par["nx"] * size, dtype=par["dtype"])
        l1local = L1(sigma=1e-1)

        y0 = Iop * x0_global
        xinv1 = PrimalDual(
            l2local,
            l1local,
            Iop,
            x0=x0_global,
            y0=y0,
            tau=0.99,
            mu=0.99,
            niter=50,
            show=False,
        )
        assert_allclose(xinv_array, xinv1, rtol=1e-6, atol=1e-10)
