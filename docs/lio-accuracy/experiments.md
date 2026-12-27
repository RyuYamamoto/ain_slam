# LIO accuracy with bounded voxel history

These results come from development runs of the fixed-lag estimator with SLAM disabled. They measure the effect of enabling history on an incremental map. The deskew, heading constraint and calibration settings were common to both arms. The numbers do not measure those changes individually.

## Configuration and acceptance criteria

Use the supplied [parameters](../../ain_lio/config/lidar_inertial_odometry.params.yaml) with 0.25 m scan and map voxels, 20 recent keyframes, four threads and incremental mapping enabled. Keep the sensor transforms fixed and use zero ground-truth time offset. Run the same binary with history disabled (the default), then enable it with

```bash
ros2 launch ain_lio lidar_inertial_odometry.launch.xml voxel_history_capacity:=4194304
```

An explicit YAML capacity overrides the launch argument. This budget limits historical samples, independently of the keyframe count. Memory consumption depends on the route. In an early full run of sequence 01, median peak RSS rose from 191.43 to 224.47 MiB.

For direct input, alternate the two configurations three times each. Compare every output timestamp and the IMU count per scan through the end of the input. For bag playback, use [replay.py](../../ain_lio/benchmark/replay.py) and [compare_replays.py](../../ain_lio/benchmark/compare_replays.py) to check sensor coverage, queue drain and recorded poses before scoring trajectories. Reject runs with missing inputs. Compare the same integer timestamps across estimators with [compare_oss.py](../../ain_lio/benchmark/compare_oss.py).

The goal for Newer College 01 was an absolute trajectory error (ATE) of at most 375 mm on common timestamps. Each common-time translation metric on 01 and 06 had to stay within 110% of the better FAST-LIO or DLIO result. Check full-run ATE, one-second relative pose error (RPE), recovery and corridor errors against the within-configuration range. Single runs can rule out a change but cannot establish a repeatable improvement.

## Why retain the first observation?

On 87 fixed matches from 01, we held the scan, initial pose and voxel sample IDs constant. Replacing only the stored rotations of samples older than the 20-keyframe window changed the heading correction by 0.07347 degrees RMS. Replacing only recent rotations changed it by 0.00176 degrees. The old samples accounted for a median 89.7% of the points. This is a sensitivity test, not an attribution of trajectory error.

Saving the first visit's centroid gave 385.77 mm common-time ATE. Averaging it with the current centroid gave 387.98 mm. Both also increased along-track error on SubT-MRS. A detour threshold delayed the first discrepancy but still allowed the return leg to diverge. Output counts alone did not detect that failure.

The retained approach starts using first observations after translation triggers a keyframe. It allows at most two correspondence updates with full observability, a lower fixed-correspondence cost and bounded correction from the IMU prediction. Loss of rank permits a retry with the original correspondences. A synthetic 230 mm step reduced position error from 27.8 to 13.6 mm. A failed target build must restore the previous history.

## Paired measurements

The three repetitions of each configuration produced identical recorded results within that configuration. Full runs produced 15,290 poses from 15,302 scans on 01, 1,189 from 1,202 on 06 and 2,729 from 2,777 on SubT-MRS. The 06 output was identical across configurations.

| Metric | Incremental centroids | With history |
|---|---:|---:|
| 01 full ATE (mm) | 587.953 | 366.359 |
| 01 full 1 s translation RPE (mm) | 65.31689 | 65.26168 |
| 01 full 1 s rotation RPE (degrees) | 1.622512 | 1.620185 |
| 01 ATE on the original 12,018 common timestamps (mm) | 608.23585 | 369.88338 |
| 01 common 1 s translation RPE (mm) | 64.324 | 64.235 |
| 01 common 10 m translation RPE (mm) | 199.891 | 199.816 |
| 01 revisit position RMSE (mm) | 859.014 | 204.935 |
| 01 median wall thickness (mm) | 342.517 | 103.002 |
| SubT-MRS along-track p95 (m) | 4.20369 | 4.11050 |
| SubT-MRS cross-track p95 (m) | 3.60740 | 0.80707 |

Wall thickness is the 95th minus the 5th percentile of point distances along each wall normal. Use the same 494,972 points on 13 panels. Twelve panels narrowed. Panel `1_0` widened from 98.234 to 101.795 mm. A thinner aggregate map does not imply that every local surface improved.

For the [IMU gap test](../../ain_lio/benchmark/imu_gap.py), replay 110 scans and 1,050 IMU messages at 0.65× with Cyclone DDS. All three pairs per sequence agreed on recovery. Sequence 01 produced 92 poses, recovered in 600,257,280 ns and had 0.587 mm position error at recovery. Sequence 06 produced 91 poses, recovered in 599,979,520 ns and had 19.977 mm error. Exclude buffer overflows from this test of intentional gaps.

## Common timestamps after correcting replay coverage

Changing both LiDAR and IMU delivery for DLIO restored all 15,302 input scans on 01. We did not isolate the effect of each QoS change. FAST-LIO and DLIO emitted 15,299 and 15,270 poses respectively on 01, and 1,198 and 1,170 on 06. The intersection after initialization and time alignment is larger than in the original comparison. Use the same intersection for every column within each row.

| Sequence | Timestamps | Translation error (mm) | ain_lio with history | FAST-LIO | DLIO |
|---|---:|---|---:|---:|---:|
| 01 | 15,262 | ATE | 366.359 | 362.163 | 362.060 |
| 01 | 15,262 | 1 s RPE | 65.262 | 68.779 | 67.042 |
| 01 | 15,262 | 10 m RPE | 194.777 | 201.648 | 192.361 |
| 06 | 1,161 | ATE | 85.297 | 81.356 | 88.747 |
| 06 | 1,161 | 1 s RPE | 147.248 | 140.217 | 152.295 |
| 06 | 1,161 | 10 m RPE | 149.269 | 142.990 | 155.795 |

All six results met the relative bound. This comparison covers scan-complete runs. Full IMU receive timestamps were unavailable for the other estimators. Default transport reliability remains a separate question.

In a separate single-run ablation on 06, compensating rotation within IMU intervals changed ATE from 85.297 to 85.206 mm but increased 1 s rotation RPE from 3.898676 to 3.898869 degrees. Compensation remains off by default. Reassociating without history increased ATE to 85.695 mm. Downweighting duplicate target points increased it to 85.751 mm.
