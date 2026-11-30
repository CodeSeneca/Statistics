import os
import numpy as np
from ase.io import read, write
from ase.optimize import BFGS
from data import SimulationBox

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

    def set_adsorbates(self, occupation_pattern: np.array, anchor_index: int, offset: float):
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
                self._set_adsorbate(anchor_index=anchor_index, place_index=i, offset=offset)

        # Convert everything back to direct coordinates
        self._surface = self._surface.convert()
        self._adsorbate = self._adsorbate.convert()
        self._combined_system = self._combined_system.convert()

        return self._combined_system

    def _set_adsorbate(self, anchor_index: int, place_index: int, offset: float):
        """Set an adsorbate onto the surface by adding the new adsorbate to self._combined_system
        
        anchor_index index of the adsorbate atom anchoring to the surface
        place_index  corresponding surface atom where the anchor_index anchors to
        offset       bonding distance between anchoring and surface atom (in cartesian coordinates)
        """

        anchor_atom = self._adsorbate.get_atoms()[anchor_index]
        place_atom = self._surface.get_atoms()[place_index]
        # Distance vector between anchor_atom and place_atom offsetted by offset
        offset_vector = np.array([0.0, 0.0, offset])
        dist_vector = anchor_atom.distance_vector_to(place_atom) + offset_vector

        # Shift all atoms within the adsorbate according to dist_vector
        for atom in self._adsorbate.get_atoms():
            shifted_atom = atom.translate(dist_vector)
            self._combined_system.add_atom(shifted_atom)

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
