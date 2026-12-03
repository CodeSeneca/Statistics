import os
from time import time_ns
import numpy as np
from ase.io import read, write
from ase.optimize import BFGS
from data import Atom, SimulationBox
from ase.data import covalent_radii
from ase.geometry import get_distances
from input_output import InputOutput

print("Importing the MACE calculator ...\n")
from mace.calculators import mace_mp

class Optimize:
    """Class Optimize: Class to set the adsorbates onto the surface and to perform geometry optimizations"""

    def __init__(self, surface, adsorbate, path, head="omol", dispersion=False, dtype="float64", device="cpu", cueq=False, verbose=0):
        # Delete an old XDATCAR and XDATCAR_accepted file
        if os.path.exists("XDATCAR"):
            os.remove("XDATCAR")

        if os.path.exists("XDATCAR_accepted"):
            os.remove("XDATCAR_accepted")

        # Verbosity tag
        self._verbose = verbose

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
    def score(cov_ij, d_ij) -> float:
        return (cov_ij / d_ij)**12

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
    def rotate_y(alpha):
        c = np.cos(alpha)
        s = np.sin(alpha)

        rotation_matrix = np.array([
            [c, 0, s],
            [0, 1, 0],
            [-s, 0, c]
        ])

        return rotation_matrix

    @staticmethod
    def rotate_zxz(alpha, beta, gamma):
        euler_matrix = Optimize.rotate_z(alpha) @ Optimize.rotate_x(beta) @ Optimize.rotate_z(gamma)
        return euler_matrix

    @staticmethod
    def rotate_zyz(alpha, beta, gamma):
        euler_matrix = Optimize.rotate_z(alpha) @ Optimize.rotate_y(beta) @ Optimize.rotate_z(gamma)
        return euler_matrix

    def get_min_energy(self) -> float:
        """Get the current minum energy"""

        return self._min_energy

    def read_box(self, filename: str) -> None:
        """Read in the current Simulation Box from filename via ASE"""

        self._atoms = read(filename)

    def write_structure(self, filename: str, fmt: str, append:bool) -> None:
        """Write the current content of self._atoms to filename via ASE"""

        write(filename, self._atoms, format=fmt, append=append)

    def set_calculator(self) -> None:
        """Set the Calculator used for all geometry optimizations"""

        self._atoms.calc = self._calc

    def optimize(self, fmax=0.02, maxstep=0.2) -> None:
        """Perform a geometry optimization for the current self._atoms object"""

        self._dyn = BFGS(atoms=self._atoms, logfile="-", trajectory=None, maxstep=maxstep)
        self._dyn.run(fmax=fmax)

        print("Writing the optimized structure to CONTCAR and to XDATCAR ...")
        self.write_structure(filename="CONTCAR", fmt="vasp", append=False)
        self.write_structure(filename="XDATCAR", fmt="vasp-xdatcar", append=True)

        # Return the final minimum energy
        self._min_energy = self._atoms.get_potential_energy()

        return self._min_energy

    def set_adsorbates(self, occupation_pattern: np.array, anchor_index: int, bonding_distance: float, lift:float,
                       score_factor:float, max_spin_angle:float, num_spin_angles: int, max_tilt_angle: float, num_tilt_angles: int,
                       max_azimuth_angle: float, num_azimuth_angles:int, min_dist_break: float) -> SimulationBox:
        """Set the adsorbates onto the surface
        
        occupation_pattern binary array describing the adsorption pattern
        anchor_index       index of the adsorbate atom anchoring to the surface
        bonding distance   bonding distance between anchoring and surface atom (in cartesian coordinates) 
        offset             shift the surface atom by [0.0, 0.0, offset] (in cartesian coordinates)    
        score_factor       prefactor in the score function
        max_spin_angle     maximum angle for the molecule's spin (in degrees)
        num_spin_angles    number of spin angles to be scanned
        max_tilt_angle     dito for the molecule's tilt
        num_tilt_angles    dito for the molecule's tilt
        min_dist_break     stop the scan of the Euler angles if the minimal distance between the newly set adsorbate and all other atoms is >= min_dist_break

        return a new SimulationBox of the combined system (surface and adsorbates)
        """

        lift = np.array( [0.0, 0.0, lift] )

        # Convert everything to cartesian coordinates if necessary
        if self._surface.is_direct():
            self._surface = self._surface.convert()
        if self._adsorbate.is_direct():
            self._adsorbate = self._adsorbate.convert()
        if self._combined_system.is_direct():
            self._combined_system = self._combined_system.convert()

        print("\nSetting the adsorbates onto the clean surface ...\n")
        start_time = time_ns()

        num_placed = 0

        # Set the adsorbates onto the surface
        for i, occ in enumerate(occupation_pattern):
            if occ:
                # Offset the surface atom by lift
                self._combined_system.get_atoms()[i] = self._combined_system.get_atoms()[i].translate(lift)

                if num_placed == 0:
                    print("Setting the first adsorbate with (0°, 0°, 0°) ...")
                    ads = self._set_adsorbate(anchor_index=anchor_index, place_index=i, bonding_distance=bonding_distance,
                                              alpha=0.0, beta=0.0, gamma=0.0)
                    for atom in ads.get_atoms():
                        self._combined_system.add_atom(atom)
                else:
                    if self._verbose == 1:
                        print(f"\nPlace {i}: placement candidates")

                    best_number, score, best_dist = self._scan_euler(anchor_index=anchor_index,
                                                          place=i,
                                                          bonding_distance=bonding_distance,
                                                          score_factor=score_factor,
                                                          max_spin_angle=max_spin_angle,
                                                          num_spin_angles=num_spin_angles,
                                                          max_tilt_angle=max_tilt_angle,
                                                          num_tilt_angles=num_tilt_angles,
                                                          max_azimuth_angle=max_azimuth_angle,
                                                          num_azimuth_angles=num_azimuth_angles,
                                                          min_dist_break=min_dist_break)
                    
                    if self._verbose:
                        print(f"Chosen no. {best_number} with score {score:.4f}.")

                InputOutput.write_poscar(self._combined_system, "POSCAR")

                num_placed += 1

        end_time = time_ns()
        elapsed_time = (end_time - start_time) / 1_000_000_000

        print(f"\nThe adsorbate placement took {elapsed_time:.2f} s.\n")

        # Convert everything back to direct coordinates
        self._surface = self._surface.convert()
        self._adsorbate = self._adsorbate.convert()
        self._combined_system = self._combined_system.convert()

        return self._combined_system

    def _scan_euler(self, anchor_index: int, place: int, bonding_distance: float, score_factor: float,
                    max_spin_angle:float, num_spin_angles: int, max_tilt_angle: float, num_tilt_angles: int,
                    max_azimuth_angle: float, num_azimuth_angles: int, min_dist_break: float) -> list:
            """Scan all Euler angles and append the optimal rotation"""
    
            # Spin angles to be scanned
            gamma_values = np.linspace(start=0, stop=max_spin_angle, num=num_spin_angles, endpoint=True)
            # Tilt angles to be scanned
            beta_values = np.linspace(start=0, stop=max_tilt_angle, num=num_tilt_angles, endpoint=True)
            # Azimuth angles to be scanned
            alpha_values = np.linspace(start=0, stop=max_azimuth_angle, num=num_azimuth_angles, endpoint=False)
    
            min_score = np.inf
            best_dist = None
            best_number = None
            best_ads = None

            if self._verbose == 1:
                print("  No.  Tilt (°) Spin (°) Azimuth (°)      Score       Minimum distance (Å)")
            
            count = 0
    
            for beta in beta_values:
    
                for gamma in gamma_values:

                    for alpha in alpha_values:

                        rotated_adsorbate = self._set_adsorbate(anchor_index=anchor_index, place_index=place,
                                                                bonding_distance=bonding_distance,
                                                                alpha=alpha, beta=beta, gamma=gamma)
                        score, min_dist = self._calc_score(rotated_adsorbate, score_factor=score_factor)

                        if self._verbose == 1:
                            print(f"{count:3d} {beta:8.2f} {gamma:8.2f} {alpha:8.2f} {score:17.4f} {min_dist:9.3f}")

                        # Break early if the minimal distance d_ij is greater than the given minimal distance between all atoms
                        if min_dist >= min_dist_break:

                            if self._verbose:
                                print(f"Stopped early since the minimal distance of {min_dist:.3f} Å >= {min_dist_break:.3f} Å.")

                            for atom in rotated_adsorbate.get_atoms():
                                self._combined_system.add_atom(atom)

                            return count, score, min_dist

                        if score < min_score:
                            min_score = score
                            best_dist = min_dist
                            best_number = count
                            best_ads = rotated_adsorbate

                        count += 1
    
            # Add the optimal rotation to self._combined_system
            for atom in best_ads.get_atoms():
                self._combined_system.add_atom(atom)
    
            return best_number, min_score, best_dist

    def _set_adsorbate(self, anchor_index: int, place_index: int, bonding_distance: float, alpha: float, beta: float, gamma: float) -> SimulationBox:
        """Set an adsorbate onto the surface.
        The (extrinsic) rotation around the three Euler angles alpha, beta, gamma in the zyz convention is applied.
        
        anchor_index index of the adsorbate atom anchoring to the surface
        place_index      corresponding surface atom where the anchor_index anchors to
        bonding distance bonding distance between anchoring and surface atom (in cartesian coordinates)
        alpha            rotation around the z axis (in degrees)
        beta             rotation around the y axis (molecules's tilt axis, in degrees)
        gamma            rotation around the z axis (molecule's spin axis, in degrees)

        return       Simulation Box with the placed atom only
        """

        anchor_atom = self._adsorbate.get_atoms()[anchor_index]

        offset_vector = np.array([0.0, 0.0, bonding_distance])
        surface_atom = self._combined_system.get_atoms()[place_index]
        surface_atom_offsetted = Atom(symbol = surface_atom.symbol,
                                      coords=surface_atom.coords + offset_vector)
        # Distance vector from the offsetted surface atom to the adsorbate atom
        dist_vector = surface_atom_offsetted.distance_vector_to(anchor_atom)

        # Rotation matrix
        R = Optimize.rotate_zyz( np.radians(alpha), np.radians(beta), np.radians(gamma) )

        rotated_atoms = []
        for atom in self._adsorbate.get_atoms():
            # Shift the atom onto the surface
            shifted_atom = atom.translate(-dist_vector)

            # Shift the atom such that surface_atom lies at (0, 0, 0)
            rotated_atom = shifted_atom.translate(-surface_atom.coords)

            # Rotate the atom and shift it back
            rotated_coords = R @ rotated_atom.coords
            rotated_atom = Atom(atom.symbol, rotated_coords)
            rotated_atom = rotated_atom.translate(surface_atom.coords)

            rotated_atoms.append(rotated_atom)

        return SimulationBox(unit_cell = self._adsorbate.get_unit_cell().copy(),
                             atoms = rotated_atoms,
                             direct = self._adsorbate.is_direct() )

    def _calc_score(self, ads: SimulationBox, score_factor: float) -> float:
        """Calculate the score function based on the distances between the newly set adsorbate
        and all other atoms in self._combined_system"""

        # i = Atom in ads, j = Atom in self._combined_system

        # Convert the SimulationBoxes into ASE Atoms objects
        ads_ase = ads.convert_to_ase()
        combined_ase = self._combined_system.convert_to_ase()

        # Matrix of all distances (m x n) with minimum image convention, computed in one call
        _, d_matrix = get_distances(ads_ase.get_positions(),
                                    combined_ase.get_positions(),
                                    cell=combined_ase.get_cell(),
                                    pbc=True)

        # Matrix of the (scaled) sums of the covalent radii (m x n)
        cov_matrix = score_factor * ( covalent_radii[ads_ase.numbers][:, None]
                                      + covalent_radii[combined_ase.numbers][None, :] )

        # Score and smallest distance d_ij
        score = np.sum( Optimize.score(cov_ij=cov_matrix, d_ij=d_matrix) )
        min_dist = np.min(d_matrix)

        return score, min_dist
