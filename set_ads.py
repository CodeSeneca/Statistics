#! /home/bechtel/progs/Statistics/.venv/bin/python

import numpy as np
from optimize import Optimize
from input_output import InputOutput

def main():
    # Read in the surface and the adsorbate structure
    surface = InputOutput.read_poscar("samples/POSCAR_surf")
    adsorbate = InputOutput.read_poscar("samples/POSCAR_ads")

    # Generate the (random) occupation pattern
    occ_pattern = np.zeros( surface.get_num_atoms() )
    # occ_pattern[ np.random.randint( 0, surface.get_num_atoms() ) ] = 1
    # occ_pattern[ np.random.randint( 0, surface.get_num_atoms() ) ] = 1
    occ_pattern[29] = 1
    occ_pattern[30] = 1

    # Set the adsorbate(s) onto the clean surface according to occ_pattern
    opt = Optimize(surface = surface,
                   adsorbate = adsorbate,
                   path = "/home/bechtel/progs/MLIP_vib_benchmarking_project/MACE_models/mace-mh-1.model")
    combined_system = opt.set_adsorbates(occupation_pattern=occ_pattern, anchor_index=5, offset=1.59)

    # Write the adsorption pattern to POSCAR
    InputOutput.write_poscar(combined_system, "POSCAR")

if __name__ == "__main__":
    main()
