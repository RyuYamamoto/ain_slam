import argparse
from pathlib import Path

from rosbag2_py import ConverterOptions, SequentialReader, SequentialWriter, StorageOptions

from compare_replays import stamp


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--begin-ns", type=int, required=True)
    parser.add_argument("--end-ns", type=int, required=True)
    parser.add_argument("--stop-ns", type=int, required=True)
    args = parser.parse_args()
    if not args.begin_ns < args.end_ns < args.stop_ns or args.output.exists():
        parser.error("require begin < end < stop and a new output directory")
    reader = SequentialReader()
    reader.open(StorageOptions(uri=str(args.source), storage_id="mcap"), ConverterOptions())
    writer = SequentialWriter()
    writer.open(StorageOptions(uri=str(args.output), storage_id="mcap"), ConverterOptions())
    for topic in reader.get_all_topics_and_types():
        writer.create_topic(topic)
    skipped = 0
    while reader.has_next():
        topic, data, received = reader.read_next()
        if received > args.stop_ns:
            break
        if topic == "/os1_cloud_node/imu" and args.begin_ns <= stamp(data) < args.end_ns:
            skipped += 1
        else:
            writer.write(topic, data, received)
    writer.close()
    if skipped == 0:
        raise ValueError("no IMU samples in the selected interval")
    print(f"omitted_imu_samples={skipped}")


if __name__ == "__main__":
    main()
