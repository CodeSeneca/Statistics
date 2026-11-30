import numpy as np
from copy import deepcopy
from ase import Atoms

class UnitCell:
    """Class UnitCell: The simulation box"""

    def __init__(self, lattice_constant: float, a1: list, a2: list, a3: list):
        # Lattice constant
        self.lattice_constant = lattice_constant
        # Lattice vectors
        self.a1 = np.array(a1)
        self.a2 = np.array(a2)
        self.a3 = np.array(a3)
        # Cell matrix build out of the lattice vectors
        self._cell_matrix = np.array([
            [ a1[0], a2[0], a3[0] ],
            [ a1[1], a2[1], a3[1] ],
            [ a1[2], a2[2], a3[2] ]
        ])
        self._cell_matrix *= self.lattice_constant
        self._inverse_cell_matrix = np.linalg.inv(self._cell_matrix)

    def copy(self):
        """Return a deep copy of the UnitCell"""

        return UnitCell(lattice_constant=self.lattice_constant,
                        a1=deepcopy(self.a1), a2=deepcopy(self.a2), a3=deepcopy(self.a3))

    def get_cell_matrix(self) -> np.array:
        return self._cell_matrix

    def get_inverse_cell_matrix(self) -> np.array:
        return self._inverse_cell_matrix

    def __str__(self) -> str:
        """String representation of the Unit Cell"""

        out_str = f"{self.lattice_constant}\n"
        out_str += f"{self.a1[0]:15.8f} {self.a1[1]:15.8f} {self.a1[2]:15.8f}\n"
        out_str += f"{self.a2[0]:15.8f} {self.a2[1]:15.8f} {self.a2[2]:15.8f}\n"
        out_str += f"{self.a3[0]:15.8f} {self.a3[1]:15.8f} {self.a3[2]:15.8f}\n\n"

        return out_str

class Atom:
    """Class Atom: An atom in the sense of chemistry"""

    def __init__(self, symbol: str, coords: list):
        # Atomic symbol according to the PSE
        self.symbol = symbol
        # Coordinates (x, y, z)
        self.coords = np.array(coords)

    def copy(self):
        """Return a deep copy of the Atom"""

        return Atom( symbol=self.symbol, coords=deepcopy(self.coords) )

    def distance_vector_to(self, other) -> np.array:
        """Return the distance vector from this to another Atom"""

        dist_vector = other.coords - self.coords

        return dist_vector

    def distance_to(self, other) -> float:
        """Return the distance between this and another Atom"""

        dist_vector = self.distance_vector_to(other)
        dist = np.sqrt(dist_vector[0]**2 + dist_vector[1]**2 + dist_vector[2]**2)

        return dist

    def translate(self, vec: np.array):
        """Shift the Atom according to vec and return the shifted Atom object"""

        new_coords = self.coords + vec
        shifted_atom = Atom(symbol=self.symbol, coords=new_coords)

        return shifted_atom

    def __str__(self) -> str:
        """String representation of an Atom"""

        return f"{self.symbol} {self.coords[0]:15.8f} {self.coords[1]:15.8f} {self.coords[2]:15.8f}"

class SimulationBox:
    """Class SimulationBox: Box of the simulation with atoms in an unit cell"""

    def __init__(self, unit_cell: UnitCell, atoms: list, direct: bool):
        # The Unit Cell
        self._unit_cell = unit_cell
        # List of all atoms
        self._atoms = atoms
        # Total number of atoms, i.e., total number of free places to adsorb
        # on the surface
        self._num_atoms = len(self._atoms)
        # Direct or cartesian coordinates
        self._direct = direct

    def copy(self):
        """Return a deep copy of the Simulation box"""

        copied_atoms = []
        for atom in self._atoms:
            copied_atoms.append( atom.copy() )

        copied_box = SimulationBox(unit_cell=self._unit_cell.copy(), atoms=copied_atoms, direct=self._direct)

        return copied_box

    def get_unit_cell(self) -> UnitCell:
        """Return the unit cell"""

        return self._unit_cell

    def get_atoms(self) -> list:
        """Return the list of all atoms"""

        return self._atoms

    def is_direct(self) -> bool:
        """Return whether we have direct coordinates or not"""

        return self._direct

    def get_num_atoms(self) -> int:
        """Get the total number of atoms in the Simulation Box"""

        return self._num_atoms

    def get_cell_matrix(self) -> np.ndarray:
        """Return the unit cell vectors a1, a2, a3 as a matrix"""

        cell_matrix = self._unit_cell.lattice_constant * np.array( [self._unit_cell.a1, self._unit_cell.a2, self._unit_cell.a3] )

        return cell_matrix

    def add_atom(self, new_atom: Atom) -> None:
        """Add a new atom to the Simulation Box"""

        self._atoms.append(new_atom)
        self._num_atoms = len(self._atoms)

    def convert(self):
        """Convert all atoms from direct to cartesian coordinates or otherwise depending on self._direct,
        but only if the atoms are given in cartesian coordinates
        
        return a copy with cartesian coordinates
        """

        cartesian_atoms = []

        if self._direct:
            cell_matrix = self._unit_cell.get_cell_matrix()
            new_direct = False
        else:
            cell_matrix = self._unit_cell.get_inverse_cell_matrix()
            new_direct = True

        for atom in self._atoms:
            cartesian_coords = list(cell_matrix @ atom.coords)
            cartesian_atom = Atom(symbol=atom.symbol, coords=cartesian_coords)
            cartesian_atoms.append(cartesian_atom)

        cartesian_box = SimulationBox(unit_cell=self._unit_cell.copy(), atoms=cartesian_atoms, direct=new_direct)

        return cartesian_box

    def convert_to_ase(self):
        """Convert the SimulationBox into an ASE Atoms object. The coordinates are always converted into cartesian units."""

        # Convert to cartesian units
        if self.is_direct():
            box = self.convert()
        else:
            box = self

        symbols = []
        positions = []

        for atom in box._atoms:
            symbols.append(atom.symbol)
            positions.append(atom.coords)

        ase_atoms = Atoms(symbols=symbols, positions=positions, cell=box._unit_cell.get_cell_matrix().T, pbc=True)

        return ase_atoms

    def __str__(self) -> str:
        """String representation of the Simulation Box"""

        out_str = "Simulation Box\n"
        out_str += "===============\n"
        out_str += self._unit_cell.__str__()
        for atom in self._atoms:
            out_str += atom.__str__() + "\n"

        out_str += f"\nTotal number of atoms: {self._num_atoms}\n"

        return out_str
