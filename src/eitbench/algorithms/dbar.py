"""Truncated t-exp D-bar inversion from masked electrode voltages."""

import numpy as np
from scipy.fft import fft2, ifft2
from scipy.linalg import eigh, helmert, pinv
from scipy.sparse.linalg import LinearOperator, gmres

from ..operators.forward import ForwardModel
from .classical import finish_estimate


class ElectrodeDN:
    """Represent the continuum DN matrix in a mean-free electrode basis."""

    def __init__(self, inverse):
        model = inverse.forward
        self.basis = helmert(model.l, full=False).T
        self.rows, self.cols = np.triu_indices(model.l - 1)
        channels, drives = np.nonzero(inverse.mask)
        inputs = (self.basis.T @ model.currents).T[drives]
        outputs = (model.measurement @ self.basis)[channels]
        # Symmetry imposes reciprocity when fitting the observed entries of the ND perturbation.
        design = outputs[:, self.rows] * inputs[:, self.cols]
        off = self.rows != self.cols
        design[:, off] += outputs[:, self.cols[off]] * inputs[:, self.rows[off]]
        inverse.ledger.check()
        self.fit, rank = pinv(
            design, rtol=inverse.parameters.boundary_map_rcond, return_rank=True
        )
        if rank == 0:
            raise ValueError("D-bar requires informative masked electrode measurements")
        continuum = ForwardModel(
            model.mesh,
            self.basis,
            self.basis.T,
            model.thickness,
            "continuum",
            model.contact,
            inverse.ledger,
        )
        uniform = np.full(model.n, inverse.background)
        reference, _, _ = continuum.solve(uniform)
        values, vectors = eigh((reference + reference.T) / 2)
        if values[0] <= 0:
            raise FloatingPointError("nonpositive continuum background ND map")
        self.white = (vectors / np.sqrt(values)) @ vectors.T
        self.conductance = inverse.background * model.thickness
        inverse.metadata.update(
            boundary_map_rank=int(rank),
            boundary_map_dimension=len(self.rows),
            boundary_map_reference="calibrated homogeneous continuum electrode averages",
        )

    def difference(self, voltages):
        coefficients = self.fit @ voltages
        delta = np.zeros((self.basis.shape[1],) * 2)
        delta[self.rows, self.cols] = coefficients
        delta[self.cols, self.rows] = coefficients
        values, vectors = eigh(self.white @ delta @ self.white)
        # Stabilize inversion against nonpositive fitted ND eigenvalues.
        stabilized = np.maximum(values, -0.85)
        change = -stabilized / (1 + stabilized)
        factors = self.white @ vectors
        return ((factors * change) @ factors.T) / self.conductance


class DBar:
    def __init__(self, inverse):
        mesh = inverse.forward.mesh
        parameters = inverse.parameters
        self.ledger = inverse.ledger
        self.dn = ElectrodeDN(inverse)
        boundary = mesh.nodes[np.unique(mesh.boundary_edges)]
        self.center = (boundary.min(axis=0) + boundary.max(axis=0)) / 2
        self.length = float(np.linalg.norm(boundary - self.center, axis=1).max())

        n = parameters.spectral_half_grid
        self.step = parameters.scattering_radius / n
        axis = self.step * np.arange(-n, n + 1)
        self.k = axis[None, :] + 1j * axis[:, None]
        self.center_index = n
        disk = (np.abs(self.k) > 0) & (
            np.abs(self.k) <= parameters.scattering_radius + 1e-12
        )
        self.disk = disk
        self.cap = parameters.scattering_cap

        # Two-point Gaussian quadrature of the exponential potential on each electrode.
        use = mesh.electrode_ids >= 0
        a, b = self.coordinates(mesh.nodes[mesh.boundary_edges[use]]).T
        half = (b - a) / (2 * np.sqrt(3))
        middle = (a + b) / 2
        positive = self.k[disk, None]
        boundary_a = np.exp(1j * positive * (middle + half))
        boundary_b = np.exp(1j * positive * (middle - half))
        weights = (
            np.eye(inverse.forward.l)[mesh.electrode_ids[use]] * mesh.length[use, None]
        )
        weights /= weights.sum(axis=0)
        self.trace = ((boundary_a + boundary_b) / 2) @ weights @ self.dn.basis
        self.test_trace = (
            ((1 / boundary_a + 1 / boundary_b) / 2).conj() @ weights @ self.dn.basis
        )

        # Embed the discrete Cauchy kernel so convolution is linear on the spectral grid.
        width = len(axis)
        offsets = self.step * np.r_[np.arange(width), np.arange(1 - width, 0)]
        offsets = offsets[None, :] + 1j * offsets[:, None]
        green = np.divide(1, offsets, out=np.zeros_like(offsets), where=offsets != 0)
        self.kernel = fft2(green) * (self.step / (2 * np.pi)) ** 2

    def coordinates(self, nodes):
        points = (np.asarray(nodes) - self.center) / self.length
        return points[..., 0] + 1j * points[..., 1]

    def spectral_data(self, voltages):
        difference = self.dn.difference(voltages)
        scattering = np.einsum("ki,ij,kj->k", self.test_trace, difference, self.trace)
        scattering = np.where(np.abs(scattering) <= self.cap, scattering, 0)
        data = np.zeros_like(self.k)
        data[self.disk] = scattering / self.k[self.disk].conj()
        return data

    def convolve(self, values):
        width = len(self.k)
        product = self.kernel * fft2(values, s=self.kernel.shape, axes=(-2, -1))
        return ifft2(product, axes=(-2, -1))[..., :width, :width]

    def reconstruct(self, voltages, nodes):
        self.ledger.check()
        scattering = self.spectral_data(voltages)
        image = np.ones(len(nodes))
        if not np.any(scattering):
            return image
        for start in range(0, len(nodes), 64):
            self.ledger.check()
            region = slice(start, start + 64)
            z = self.coordinates(nodes[region])
            data = scattering * np.exp(-2j * (z[:, None, None] * self.k).real)
            solution = np.ones_like(data)
            for _ in range(25):
                updated = 1 + self.convolve(data * solution.conj())
                error = np.max(np.abs(updated - solution), axis=(1, 2))
                solution = updated
                if np.all(error <= 1e-6):
                    break
            for i in np.flatnonzero(error > 1e-6):
                solution[i] = self.solve_integral(data[i])
            image[region] = solution[:, self.center_index, self.center_index].real ** 2
        return image

    def solve_integral(self, data):
        # Real block formulation of the conjugate-linear Fredholm equation.
        size = data.size

        def apply(vector):
            self.ledger.check()
            field = (vector[:size] + 1j * vector[size:]).reshape(data.shape)
            residual = (field - self.convolve(data * field.conj())).ravel()
            return np.r_[residual.real, residual.imag]

        rhs = np.r_[np.ones(size), np.zeros(size)]
        operator = LinearOperator((2 * size, 2 * size), matvec=apply, dtype=float)
        vector, info = gmres(operator, rhs, x0=rhs, atol=1e-8, maxiter=12)
        if info:
            raise FloatingPointError("D-bar Fredholm solve did not converge")
        return (vector[:size] + 1j * vector[size:]).reshape(data.shape)


def dbar(inverse):
    algorithm = DBar(inverse)
    voltage = inverse.initial.residual * inverse.scale
    relative = algorithm.reconstruct(voltage, inverse.forward.mesh.nodes)
    return finish_estimate(inverse, relative - 1, "dbar_complete")
