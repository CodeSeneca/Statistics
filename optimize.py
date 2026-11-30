import os
import numpy as np
from ase.io import read, write
from ase.optimize import BFGS
from data import Atom, SimulationBox

print("Importing the MACE calculator ...\n")
from mace.calculators import mace_mp

class Optimize:
    """Class Optimize: Class to set the adsorbates onto the surface and to perform geometry optimizations"""

    def __init__(self, surface, adsorbate, path, head="omol", dispersion=False, dtype="float64", device="cpu", cueq=False):
        # Delete an old XDATCAR and XDATCAR_accepted file
        if os.path.exists("XDATCAR"):
            os.remove("XDATCAR")

        if os.path.exists("XDATCAR_accepted"):
            os.remove("XDATCAR_accepted")

        # Surface and adsorbate atoms (in cartesian coordinates)
        self._surface = surface
        self._adsorbate = adsorbate
        # Combined system of surface and adsorbates
        self._combined_system = self._surface.copy()

        # Atoms object for ASE
        self._atoms = None

        # Dynamics object for ASE to perform geometry optimizations
        self._dyn = None

        # Current minimum energy
        self._min_energy = None

        # Initialize the MACE calculator
        self._calc = mace_mp(model=path, head=head, dispersion=dispersion, default_dtype=dtype, device=device, enable_cueq=cueq)

    @staticmethod
    def rotate_z(alpha):
        c = np.cos(alpha)
        s = np.sin(alpha)

        rotation_matrix = np.array([
            [c, -s, 0],
            [s, c, 0],
            [0, 0, 1]
        ])

        return rotation_matrix

    @staticmethod
    def rotate_x(alpha):
        c = np.cos(alpha)
        s = np.sin(alpha)

        rotation_matrix = np.array([
            [1, 0, 0],
            [0, c, -s],
            [0, s, c]
        ])

        return rotation_matrix

    @staticmethod
    def rotate_zxz(alpha, beta, gamma):
        euler_matrix = Optimize.rotate_z(alpha) @ Optimize.rotate_x(beta) @ Optimize.rotate_z(gamma)
        return euler_matrix

    def read_box(self, filename: str) -> None:
        """Read in the current Simulation Box from filename via ASE"""

        self._atoms = read(filename)

    def write_structure(self, filename: str, fmt: str, append:bool) -> None:
        """Write the current content of self._atoms to filename via ASE"""

        write(filename, self._atoms, format=fmt, append=append)

    def get_min_energy(self) -> float:
        """Get the current minum energy"""

        return self._min_energy

    def set_calculator(self) -> None:
        """Set the Calculator used for all geometry optimizations"""

        self._atoms.calc = self._calc

    def set_adsorbates(self, occupation_pattern: np.array, anchor_index: int, offset: float) -> None:
        """Set the adsorbates onto the surface
        
        occupation_pattern binary array describing the adsorption pattern
        return a new SimulationBox of the combined system (surface and adsorbates)
        """

        # Convert everything to cartesian coordinates if necessary
        if self._surface.is_direct():
            self._surface = self._surface.convert()
        if self._adsorbate.is_direct():
            self._adsorbate = self._adsorbate.convert()
        if self._combined_system.is_direct():
            self._combined_system = self._combined_system.convert()

        # Set the adsorbates onto the surface
        for i, occ in enumerate(occupation_pattern):
            if occ:
                self._scan_euler(anchor_index, i, offset)

        # Convert everything back to direct coordinates
        self._surface = self._surface.convert()
        self._adsorbate = self._adsorbate.convert()
        self._combined_system = self._combined_system.convert()

        return self._combined_system

    def _scan_euler(self, anchor_index, place, offset):
        # Angles to be scanned
        gamma_values = np.linspace(start=0, stop=90, num=7, endpoint=True)

        for gamma in gamma_values:
            # Set the adsorbate onto the surface
            rotated_adsorbate = self._set_adsorbate(anchor_index=anchor_index, place_index=place,
                                                offset=offset,
                                                alpha=0, beta=0, gamma=gamma)

        # Add the optimal rotation to self._combined_system
        for atom in rotated_adsorbate.get_atoms():
            self._combined_system.add_atom(atom)

    def _set_adsorbate(self, anchor_index: int, place_index: int, offset: float, alpha: float, beta: float, gamma: float) -> SimulationBox:
        """Set an adsorbate onto the surface by adding the new adsorbate to self._combined_system.
        The extrinsic rotation around the three Euler angles alpha, beta, gamma in the zxz convention is applied.
        
        anchor_index index of the adsorbate atom anchoring to the surface
        place_index  corresponding surface atom where the anchor_index anchors to
        offset       bonding distance between anchoring and surface atom (in cartesian coordinates)
        alpha        rotation around the z axis (in degrees)
        beta         rotation around the x axis (molecules's tilt axis, in degrees)
        gamma        rotation around the z axis (molecule's spin axis, in degrees)

        return       Simulation Box with the placed atom only
        """

        anchor_atom = self._adsorbate.get_atoms()[anchor_index]

        offset_vector = np.array([0.0, 0.0, offset])
        surface_atom = self._surface.get_atoms()[place_index]
        surface_atom_offsetted = Atom(symbol = surface_atom.symbol,
                                      coords=surface_atom.coords + offset_vector)
        # Distance vector from the offsetted surface atom to the adsorbate atom
        dist_vector = surface_atom_offsetted.distance_vector_to(anchor_atom)

        rotated_atoms = []
        for atom in self._adsorbate.get_atoms():
            # Shift the atom onto the surface
            shifted_atom = atom.translate(-dist_vector)

            # Shift the atom such that surface_atom lies at (0, 0, 0)
            rotated_atom = shifted_atom.translate(-surface_atom.coords)

            # Rotate the atom and shift it back
            rotated_coords = Optimize.rotate_zxz( np.radians(alpha), np.radians(beta), np.radians(gamma) ) @ rotated_atom.coords
            rotated_atom = Atom(atom.symbol, rotated_coords)
            rotated_atom = rotated_atom.translate(surface_atom.coords)

            rotated_atoms.append(rotated_atom)

        return SimulationBox(unit_cell = self._adsorbate.get_unit_cell().copy(),
                             atoms = rotated_atoms,
                             direct = self._adsorbate.is_direct() )

    def optimize(self, fmax) -> None:
        """Perform a geometry optimization for the current self._atoms object"""

        self._dyn = BFGS(atoms=self._atoms, logfile="-", trajectory=None)
        self._dyn.run(fmax=fmax)

        print("Writing the optimized structure to CONTCAR and to XDATCAR ...")
        self.write_structure(filename="CONTCAR", fmt="vasp", append=False)
        self.write_structure(filename="XDATCAR", fmt="vasp-xdatcar", append=True)

        # Return the final minimum energy
        self._min_energy = self._atoms.get_potential_energy()

        return self._min_energy
