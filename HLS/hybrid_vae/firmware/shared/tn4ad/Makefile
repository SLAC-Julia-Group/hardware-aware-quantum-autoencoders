# Define target output
target: build

# Define User's version number
export EXPORT_VERSION = 1.0

# Define Vendor Name
export EXPORT_VENDOR = SLAC

# Define if we are skipping csim to reduce build time
export SKIP_CSIM = 0

# Define if we are skipping cosim to reduce build time
export SKIP_COSIM = 1

# Define HLS RTL Co-Simulation Tool
export HLS_SIM_TOOL = vcs

# Set ARGV, CFLAGs, LDFLAGs, MFLAGS
export CFLAGS  = -I$(PWD)/include -I$(TOP_DIR)/submodules/snl/include
export LDFLAGS = 
export MFLAGS  = 
export ARGV    = 

# Set TOP_DIR to be the base directory for which the build directory resides
export TOP_DIR  = $(abspath $(PWD)/../..)

# Use top level makefile
include $(TOP_DIR)/submodules/ruckus/system_vitis_hls.mk
