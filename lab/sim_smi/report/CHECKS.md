# Simulation Checks (`sim_smi` v1)

- Wall time (15 reps x 3 conditions = 45): 879.2 s
- Minimum n_ok across all cells: 15 / 15
- Any non-finite performance metric: FALSE

## Key Comparison (delta = 0 vs delta = 1.6)
 delta     method      bias bias_mcse   rmse coverage
   0.0    cut_det -0.020934   0.04043 0.1527   0.8667
   0.0    smi_025 -0.006475   0.04128 0.1546   0.8667
   0.0    smi_050 -0.001262   0.04155 0.1555   0.9333
   0.0    smi_075  0.001322   0.04161 0.1557   0.9333
   0.0    smi_100  0.002911   0.04163 0.1558   0.9333
   0.0 joint_elgm  0.009895   0.04206 0.1577   0.9333
   1.6    cut_det -0.005475   0.04067 0.1523   0.8667
   1.6    smi_025 -0.039907   0.04086 0.1580   0.8667
   1.6    smi_050 -0.048637   0.04092 0.1606   0.8667
   1.6    smi_075 -0.051642   0.04086 0.1614   0.8667
   1.6    smi_100 -0.052987   0.04078 0.1615   0.8667
   1.6 joint_elgm -0.081510   0.04172 0.1761   0.9333
