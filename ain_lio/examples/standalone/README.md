# ROS ノードを起動せずに LIO を使う

[main.cpp](main.cpp) は静止中の IMU と、直交する 3 面の点群を入力し、最初に推定できた時刻と姿勢行列を表示する。合成データでは時刻が 100200000000 ns、姿勢が数値誤差の範囲で単位行列になる。実センサー向けの設定例は [ROS 用の設定](../../config/lidar_inertial_odometry.params.yaml) を参照。

## 実行

[ビルド手順](../../../README.md#build) で ain_lio をインストールした後、ワークスペースの環境を読み込み、リポジトリ直下で実行する。通常の colcon の個別インストールでは次のように指定する。

```bash
source "$WS/install/setup.bash"
cmake -S ain_lio/examples/standalone -B build/standalone \
  -DCMAKE_PREFIX_PATH="$WS/install/ain_lio" -DCMAKE_BUILD_TYPE=Release
cmake --build build/standalone
./build/standalone/standalone_lio
```

`WS` はワークスペースの絶対パスに設定する。`--merge-install` を使った場合のプレフィックスは `$WS/install`。本体のビルドには ament と ROS の開発環境が必要。利用側の CMake は ROS メッセージや rclcpp を要求しない。実行時には ain_core、fast_gicp、GTSAM などの共有ライブラリを解決できる環境が必要になる。

## 既存の C++ アプリに組み込む

```cmake
find_package(ain_lio_core REQUIRED CONFIG)
target_link_libraries(my_app PRIVATE ain_lio::core)
```

ROS パッケージから推定器を直接呼ぶ場合も、このターゲットを使う。Jazzy で `ament_target_dependencies(my_app ain_lio)` だけを指定すると、メッセージ用のターゲットが選ばれ、推定器のヘッダは見つからない。

公開ヘッダは [lidar_inertial_odometry.hpp](../../include/lidar_inertial_odometry/lidar_inertial_odometry.hpp)。C++20、Eigen、PCL の公開依存はターゲットから伝わる。

- **設定**　`AinLio::LioConfig config{}` を値初期化し、使用する推定方式の設定を与える。この例は `FixedLag` を使う。角度は rad で渡す。ROS パラメータで度を使う項目はノードが変換している。点群のボクセル幅と車体を除く範囲は最初の入力前に設定する。
- **座標系・単位**　点群と IMU はあらかじめ同じ車体座標系に変換する。座標に NaN や無限大を含む点群は、PCL がボクセル化の際に無効な点を除けるよう `is_dense = false` にする。点群は m、加速度は重力を含む m/s²、角速度は rad/s。コンストラクタの第 2 引数が true なら静止時の IMU から初期姿勢を決める。false なら `insert_initial_pose` で初期姿勢を渡す。
- **時刻・所有権**　同じ時計の LiDAR 基準時刻を整数 ns、IMU 時刻を秒で渡す。IMU は時刻順に入力し、スキャンの最初と最後の両方をカバーする。`time_offsets` は基準時刻から各点までの秒数で、点順に 1 点 1 値。空なら点ごとの移動補正を行わない。`insert_points` は点群の所有権を受け取り、空の点群、時刻数の不一致、非有限のオフセットを `std::invalid_argument` で拒否する。
- **処理**　`process` は 1 スレッドから呼ぶ。初期化中、IMU 待ち、非同期地図の構築待ちでは結果が空になることがある。`process(&consumed)` でスキャンが推定処理に渡ったか確認できる。例では入力と地図構築の通知をセマフォで受け、期限まで結果を待つ。通知コールバックは入力スレッドと地図構築スレッドから並行して呼ばれるため、スレッドセーフにし、例外を外へ出さない。通知先は本体の破棄まで生存させる。
- **出力**　`Result::pose` は車体座標から地図座標への変換。`deskew_scan` はスキャン基準時刻の車体座標系の点群。`covariance` は取得できた場合のみ値を持ち、`imu_only` は地図照合が成立しなかった場合に true になる。
