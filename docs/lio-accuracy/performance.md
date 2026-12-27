# LIO matching time and memory

These measurements compare intermediate development versions using the [same accuracy configuration](experiments.md) with 4,194,304 historical samples. They describe different stages of the optimization. Neither the full series nor the default configuration was timed against the initial release.

## Full sequences with direct input

The first change stored compact keyframes and reused neighbors during reassociation. Later changes reused pose interpolation at equal timestamps and factored the point-to-plane coefficient matrix in place. Keep thread count, map and scan resolutions, optimizer settings and outputs fixed. Measure maximum resident set size (RSS) with `/usr/bin/time -v`. Use three runs per version and compare the median in MiB. Other jobs ran concurrently, so these runs establish memory use and output consistency only.

| Sequence | Scans / poses | Initial | Compact frames and neighbor reuse | After interpolation and QR changes |
|---|---:|---:|---:|---:|
| Newer College 01 | 15,302 / 15,290 | 224.47 | 181.30 | 183.03 |
| Newer College 06 | 1,202 / 1,189 | 120.66 | 106.55 | 107.48 |
| SubT-MRS | 2,777 / 2,729 | 66.02 | 59.38 | 59.83 |

The recorded pose sequences matched byte for byte, as did the deskewed cloud hashes collected on 06 and SubT-MRS. Verify IMU counts per scan and the final timestamp before comparing RSS. The wall and trajectory measurements in the accuracy report use the same poses. We did not extract walls again for timing.

In an isolated QR comparison on 06, median solve p95 fell from 8.963 to 8.395 ms and median peak RSS rose from 106.598 to 107.590 MiB. Both changes exceeded the within-version ranges. A separate allocator experiment reduced the difference but changed CPU affinity and increased system time. We kept the allocator settings unchanged and count the QR change as a solve-time improvement only.

## Paired 1× playback on Newer College 01

Start with compact frames and neighbor reuse already enabled. Compare against the version with interpolation reuse and in-place QR. Publish static transforms before playback. Use four threads on CPUs 6, 7, 16 and 17. Alternate the order of three pairs (AB, BA, AB). Another full replay ran on a separate set of CPUs. All six runs received 1,670 scans and 16,701 IMU messages and recorded 1,658 poses with covariance. No gaps after initialization, duplicates or queued scans remained. Both outputs, IMU counts per scan and the timestamps, keyframe counts and point counts for all 121 map builds matched.

The table shows three runs per version. The last column is the larger of the two within-version ranges. Each latency is the 95th percentile within a run. Asynchronous map builds overlap other work. Do not sum stage percentiles.

| Metric | A | B | Median change | Larger range |
|---|---|---|---:|---:|
| Deskew (ms) | 1.471 / 1.567 / 1.518 | 0.393 / 0.510 / 0.379 | −1.125 | 0.131 |
| Matching (ms) | 21.065 / 22.076 / 21.327 | 20.059 / 20.379 / 19.576 | −1.268 | 1.011 |
| Solve (ms) | 6.923 / 7.119 / 6.862 | 6.943 / 6.966 / 6.789 | +0.020 | 0.257 |
| Asynchronous map build (ms) | 22.038 / 23.711 / 22.015 | 25.371 / 24.167 / 23.823 | +2.129 | 1.696 |
| I/O (ms) | 3.910 / 3.708 / 3.663 | 3.186 / 3.334 / 3.295 | −0.413 | 0.247 |
| Processing start to publication (ms) | 35.080 / 36.150 / 35.343 | 33.038 / 33.997 / 32.759 | −2.305 | 1.238 |
| Callback start to publication (ms) | 36.423 / 37.529 / 36.601 | 33.809 / 34.724 / 33.447 | −2.792 | 1.277 |
| CPU time per pose (ms) | 95.434 / 96.291 / 96.031 | 88.420 / 90.000 / 87.033 | −7.611 | 2.967 |
| Peak RSS (MiB) | 234.47 / 251.45 / 246.48 | 233.66 / 233.93 / 235.12 | −12.55 | 16.98 |

Median processing-to-publication p95 fell 6.5%. Asynchronous map build p95 increased beyond the observed range. Peak RSS on this prefix stayed within the range. Under heavier concurrent load the latency difference also fell within the range. These results do not establish a 30 ms budget or justify enabling history by default.

## Full 1× playback checks

With static transforms available before playback, 01 received all 15,302 scans and 153,014 IMU messages. Both pose topics recorded 15,290 messages each. All 1,342 map builds matched the previous run by timestamp, keyframe count and point count. Processing-to-publication p95 was 36.51 ms, callback-to-publication p95 was 141.06 ms and peak RSS was 297.13 MiB. On 06 the corresponding figures were 28.25 ms, 29.42 ms and 226.48 MiB for 1,202 scans, 12,019 IMU messages and 1,189 poses. Neither sequence had gaps after initialization, duplicates or pending scans. These were single runs under different loads.

## DLIO test data

The [official dataset notes](https://github.com/vectr-ucla/direct_lidar_inertial_odometry/blob/c8acc37/README.md#test-data) identify different sensors. Neither bag supplies ground truth, static transforms or unit-specific calibration. No trajectory accuracy ranking is possible.

- **aggressive (OS1-32)** used the nominal [DLIO configuration](https://github.com/vectr-ucla/direct_lidar_inertial_odometry/blob/c8acc37/cfg/dlio.yaml#L30-L37). The IMU-to-sensor rotation is identity and translation is (6.253, −11.775, 7.645) mm. Publish the inverse as TF from `aquila2/os_imu` to `aquila2/os_sensor`. This is a nominal comparison. The specific unit's extrinsics remain unknown.
- **trees-dome (OSDome)** has 5,237 scans. Its IMU-to-sensor transform and cloud frame are unverified. Exclude it until the recording's metadata or corresponding transforms are available.

On aggressive, replay all 1,472 scans at 1× with reliable, keep-all publishers for both sensors. Record poses only. DLIO used revision `c8acc37` with timing and pose instrumentation and its original subscriptions. Each pair used two physical cores with SMT. Alternate order across three pairs. Both implementations received all scans and produced 1,450 (ain_lio) and 1,410 (DLIO) poses. Compare 1,392 common inputs after four seconds. Median callback-to-publication p95 was 23.09 vs 8.38 ms and median peak RSS was 104.61 vs 126.11 MiB. The implementations differ in internal outputs and pose reference times. A later ain_lio run set reduced median peak RSS to 95.23 MiB but did not demonstrate a latency improvement.
