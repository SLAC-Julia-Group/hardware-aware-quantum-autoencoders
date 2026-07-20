set_part {xcu200-fsgd2104-2-e}
create_clock -period 5.5 -name clk
set_clock_uncertainty 0.2 clk
config_op mul -impl dsp -latency 1
config_op add -latency 0
