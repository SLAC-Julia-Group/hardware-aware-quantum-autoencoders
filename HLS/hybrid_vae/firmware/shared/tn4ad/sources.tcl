##############################################################################
## This file is part of 'Vivado HLS Example'.
## It is subject to the license terms in the LICENSE.txt file found in the
## top-level directory of this distribution and at:
##    https://confluence.slac.stanford.edu/display/ppareg/LICENSE.html.
## No part of 'Vivado HLS Example', including this file,
## may be copied, modified, propagated, or distributed except according to
## the terms contained in the LICENSE.txt file.
##############################################################################

# Set the top level module
set_top tn4ad

# Add submodule code
add_files     -cflags $::env(CFLAGS) $::env(PROJ_DIR)/src/QML_QAE.cc
add_files -tb -cflags $::env(CFLAGS) $::env(PROJ_DIR)/src/Test.cc
# HYBRID_VAE correlator-d3 double-precision reference, testbench-only — Test.cc
# calls it on every event to cross-check the fixed-point kernel against the
# SW model.
add_files -tb -cflags $::env(CFLAGS) $::env(PROJ_DIR)/src/hybrid_vae_inference_ref.cpp