# Load RUCKUS environment and library
source -quiet $::env(RUCKUS_DIR)/vivado_proc.tcl

# Load RTL source Code
loadSource -dir "$::DIR_PATH/rtl"

# Load HLS .ZIP output file
loadZipIpCore  -repo_path $::env(IP_REPO) -path "$::DIR_PATH/ip/BES_ELM_MLP.zip"
if { [get_ips BES_ELM_MLP_0] eq ""  } {
   create_ip -name BES_ELM_MLP -vendor SLAC -library hls -version 1.0 -module_name BES_ELM_MLP_0
}