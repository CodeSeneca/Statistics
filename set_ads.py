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
    occ_pattern[28] = 1
    occ_pattern[29] = 1
    occ_pattern[30] = 1

    # Set the adsorbate(s) onto the clean surface according to occ_pattern
    opt = Optimize(surface = surface,
                   adsorbate = adsorbate,
                   path = "/home/bechtel/progs/MLIP_vib_benchmarking_project/MACE_models/mace-mh-1.model",
                   verbose = 1)

    opt.set_adsorbates(occupation_pattern=occ_pattern,
                       anchor_index=5,
                       bonding_distance=1.59,
                       lift=0.50,
                       score_factor=0.80,
                       shift_max=0.70,
                       num_shift_rings=7,
                       num_shift_dirs=7,
                       max_spin_angle=120,
                       num_spin_angles=7,
                       max_tilt_angle=35,
                       num_tilt_angles=7,
                       max_azimuth_angle=360,
                       num_azimuth_angles=7,
                       min_dist_break=1.30,
                       quick_geoopt_steps=50)

    print("Performing the final geometry optimization")
    print("------------------------------------------\n")
    energy = opt.optimize(method="mace", fmax=0.02)

if __name__ == "__main__":
    main()
