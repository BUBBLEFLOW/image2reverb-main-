Version2
T60 mean(%):-0.10 | std(%):72.81
DRR: DescribeResult(nobs=1829, minmax=(-9.872790293908196, 1.7196450981557816), mean=-0.24503660119731877, variance=2.308748673702761, skewness=-1.7627407173091418, kurtosis=4.999283550136294)
DRR mean(%):-24.50 | std(%):151.95

Depth backend:
The default depth model is now Depth Anything V2 metric indoor (Hypersim, meters).
Put the official checkpoint at:
  checkpoints/depth_anything_v2_metric_hypersim_vitl.pth
and make the official Depth-Anything-V2/metric_depth package importable as depth_anything_v2.
Use --depth_anything_encoder vitb/vitl/etc. if your checkpoint size is not inferable from the filename.
This copy includes the official source under:
  third_party/Depth-Anything-V2/metric_depth
