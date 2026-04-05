"""
src/extract_db3.py
Extracts EuRoC IMU + ground truth CSVs from a ROS2 .db3 bag file.
Uses rosbags library — no ROS2 installation needed.

Usage:
    python src/extract_db3.py --db3 /path/to/V1_01_easy.db3
    python src/extract_db3.py --db3 /path/to/V1_01_easy.db3 --inspect
"""

import argparse
import csv
import struct
import sqlite3
from pathlib import Path


# ─────────────────────────────────────────────────────────────────────────────
# SQLite inspection
# ─────────────────────────────────────────────────────────────────────────────

def inspect_bag_sqlite(db3_path: Path) -> dict:
    """Read topic names and types directly from SQLite without rosbags.

    Returns:
        {topic_name: {'id': int, 'type': str, 'count': int}}
    """
    conn = sqlite3.connect(str(db3_path))
    cur  = conn.cursor()
    rows = cur.execute("SELECT id, name, type FROM topics").fetchall()
    topics = {}
    for tid, name, ttype in rows:
        count = cur.execute(
            "SELECT COUNT(*) FROM messages WHERE topic_id=?", (tid,)
        ).fetchone()[0]
        topics[name] = {"id": tid, "type": ttype, "count": count}
    conn.close()
    return topics


def find_best_topic(topics: dict, candidates: list) -> str | None:
    """Return the first candidate topic name that exists in topics dict."""
    for c in candidates:
        if c in topics:
            return c
    return None


# ─────────────────────────────────────────────────────────────────────────────
# CDR parsers (fallback when rosbags unavailable)
# ─────────────────────────────────────────────────────────────────────────────

def _skip_string(data: bytes, offset: int) -> int:
    """Skip a CDR string (uint32 length + chars), returning new 4-byte aligned offset.

    CDR string encoding: 4-byte little-endian length N, then N bytes of chars.
    After the string the offset must be aligned to a 4-byte boundary.
    """
    length = struct.unpack_from('<I', data, offset)[0]
    offset += 4 + length
    return (offset + 3) & ~3   # align to 4 bytes


def parse_imu_cdr(data: bytes):
    """Parse sensor_msgs/msg/Imu CDR bytes → (ts_ns, wx, wy, wz, ax, ay, az).

    CDR layout (ROS2):
        [0..3]   4-byte CDR header
        [4..11]  Header.stamp.sec (int32) + nanosec (uint32)
        [12..]   frame_id string (skipped)
                 orientation quaternion: 4 × float64  (skipped)
                 orientation_covariance: 9 × float64  (skipped)
                 angular_velocity: 3 × float64
                 angular_velocity_covariance: 9 × float64  (skipped)
                 linear_acceleration: 3 × float64

    Returns None on any parse error.
    """
    try:
        o = 4  # skip 4-byte CDR encapsulation header
        sec, nsec = struct.unpack_from('<iI', data, o)
        o += 8
        ts = int(sec) * 10**9 + int(nsec)
        o  = _skip_string(data, o)          # frame_id
        o += 4 * 8                           # orientation quaternion (skip)
        o += 9 * 8                           # orientation_covariance (skip)
        wx, wy, wz = struct.unpack_from('<ddd', data, o)
        o += 24
        o += 9 * 8                           # angular_velocity_covariance (skip)
        ax, ay, az = struct.unpack_from('<ddd', data, o)
        return ts, wx, wy, wz, ax, ay, az
    except Exception:
        return None


def parse_odometry_cdr(data: bytes):
    """Parse nav_msgs/msg/Odometry CDR → (ts, px, py, pz, qw, qx, qy, qz, vx, vy, vz).

    CDR layout:
        [0..3]   CDR header
        [4..11]  Header stamp
        [12..]   frame_id, child_frame_id strings (skipped)
                 pose.pose.position:    3 × float64
                 pose.pose.orientation: 4 × float64  (xyzw order in CDR)
                 pose.covariance:       36 × float64 (skipped)
                 twist.twist.linear:    3 × float64

    Returns None on any parse error.
    """
    try:
        o = 4
        sec, nsec = struct.unpack_from('<iI', data, o)
        o += 8
        ts = int(sec) * 10**9 + int(nsec)
        o  = _skip_string(data, o)   # frame_id
        o  = _skip_string(data, o)   # child_frame_id
        px, py, pz = struct.unpack_from('<ddd', data, o)
        o += 24
        qx, qy, qz, qw = struct.unpack_from('<dddd', data, o)
        o += 32
        o += 36 * 8                  # pose covariance (skip)
        vx, vy, vz = struct.unpack_from('<ddd', data, o)
        return ts, px, py, pz, qw, qx, qy, qz, vx, vy, vz
    except Exception:
        return None


def parse_pose_stamped_cdr(data: bytes):
    """Parse geometry_msgs/msg/PoseStamped CDR → (ts, px,py,pz, qw,qx,qy,qz, 0,0,0).

    Velocity is unavailable for PoseStamped; zeros are returned.
    Returns None on any parse error.
    """
    try:
        o = 4
        sec, nsec = struct.unpack_from('<iI', data, o)
        o += 8
        ts = int(sec) * 10**9 + int(nsec)
        o  = _skip_string(data, o)
        px, py, pz = struct.unpack_from('<ddd', data, o)
        o += 24
        qx, qy, qz, qw = struct.unpack_from('<dddd', data, o)
        return ts, px, py, pz, qw, qx, qy, qz, 0.0, 0.0, 0.0
    except Exception:
        return None


def parse_transform_stamped_cdr(data: bytes):
    """Parse geometry_msgs/msg/TransformStamped CDR → (ts, px,py,pz, qw,qx,qy,qz, 0,0,0).

    CDR layout:
        [0..3]   CDR header
        [4..11]  Header stamp  (sec int32 + nanosec uint32)
        [12..]   frame_id string
                 child_frame_id string
                 transform.translation: 3 × float64   (x, y, z)
                 transform.rotation:    4 × float64   (x, y, z, w)

    Used for EuRoC Vicon topics (geometry_msgs/msg/TransformStamped).
    Returns None on any parse error.
    """
    try:
        o = 4
        sec, nsec = struct.unpack_from('<iI', data, o)
        o += 8
        ts = int(sec) * 10**9 + int(nsec)
        o  = _skip_string(data, o)   # frame_id
        o  = _skip_string(data, o)   # child_frame_id
        tx, ty, tz = struct.unpack_from('<ddd', data, o)
        o += 24
        rx, ry, rz, rw = struct.unpack_from('<dddd', data, o)
        return ts, tx, ty, tz, rw, rx, ry, rz, 0.0, 0.0, 0.0
    except Exception:
        return None


# ─────────────────────────────────────────────────────────────────────────────
# rosbags extraction (preferred)
# ─────────────────────────────────────────────────────────────────────────────

def extract_with_rosbags(db3_path: Path, out_dir: Path):
    """Use the rosbags library to extract CSVs cleanly.

    Tries ROS2_HUMBLE typestore first, then falls back to ROS2_FOXY.
    Auto-detects IMU and ground-truth topics by name, then by message type.

    Args:
        db3_path: Path to the .db3 file (the parent folder is the bag).
        out_dir:  Destination directory for the two CSV files.

    Returns:
        (imu_rows, gt_rows) — lists of parsed row tuples.
    """
    from rosbags.rosbag2 import Reader
    from rosbags.typesys import Stores, get_typestore

    typestore = get_typestore(Stores.ROS2_HUMBLE)
    bag_folder = db3_path.parent

    IMU_TOPICS = [
        '/imu0', '/imu', '/mavros/imu/data_raw', '/mavros/imu/data',
        '/fcu/imu', '/sensor_msgs/imu',
    ]
    GT_TOPICS = [
        '/groundtruth', '/ground_truth', '/odometry',
        '/mavros/local_position/odom', '/vicon/pose',
        '/pose', '/gt_pose', '/mavros/vision_pose/pose',
        '/leica/position',
        # EuRoC ROS2 bag — Vicon topic (TransformStamped)
        '/vicon/firefly_sbx/firefly_sbx',
        '/vicon/firefly_sbx',
    ]

    imu_rows: list = []
    gt_rows:  list = []

    with Reader(str(bag_folder)) as reader:
        print("\n📋 Topics in bag:")
        for conn in reader.connections:
            print(f"   {conn.topic}  ({conn.msgtype})")

        available = {c.topic: c for c in reader.connections}
        imu_topic = next((t for t in IMU_TOPICS if t in available), None)
        gt_topic  = next((t for t in GT_TOPICS  if t in available), None)

        # Auto-detect by message type if name not matched
        if not imu_topic:
            for c in reader.connections:
                if 'Imu' in c.msgtype:
                    imu_topic = c.topic
                    print(f"   Auto-detected IMU: {imu_topic}")
                    break

        if not gt_topic:
            for c in reader.connections:
                if ('Odometry' in c.msgtype or 'PoseStamped' in c.msgtype
                        or 'TransformStamped' in c.msgtype):
                    gt_topic = c.topic
                    print(f"   Auto-detected GT: {gt_topic}")
                    break

        if not imu_topic:
            raise RuntimeError("No IMU topic found. Topics: " + str(list(available)))
        if not gt_topic:
            raise RuntimeError("No GT topic found. Topics: " + str(list(available)))

        print(f"\n✅ IMU topic: {imu_topic}")
        print(f"✅ GT topic:  {gt_topic}")

        conns = [c for c in reader.connections
                 if c.topic in (imu_topic, gt_topic)]

        for conn, timestamp, rawdata in reader.messages(connections=conns):
            # Try primary typestore, then fallback
            msg = None
            for ts_attempt in [typestore]:
                try:
                    msg = ts_attempt.deserialize_cdr(rawdata, conn.msgtype)
                    break
                except Exception:
                    pass
            if msg is None:
                try:
                    from rosbags.typesys import Stores as S2
                    ts2 = get_typestore(S2.ROS2_FOXY)
                    msg = ts2.deserialize_cdr(rawdata, conn.msgtype)
                except Exception:
                    continue

            if conn.topic == imu_topic:
                try:
                    ts_ns = (int(msg.header.stamp.sec) * 10**9
                             + int(msg.header.stamp.nanosec))
                    imu_rows.append([
                        ts_ns,
                        msg.angular_velocity.x,
                        msg.angular_velocity.y,
                        msg.angular_velocity.z,
                        msg.linear_acceleration.x,
                        msg.linear_acceleration.y,
                        msg.linear_acceleration.z,
                    ])
                except Exception:
                    continue

            elif conn.topic == gt_topic:
                try:
                    ts_ns = (int(msg.header.stamp.sec) * 10**9
                             + int(msg.header.stamp.nanosec))
                    # nav_msgs/Odometry
                    if hasattr(msg, 'pose') and hasattr(msg.pose, 'pose'):
                        p = msg.pose.pose.position
                        q = msg.pose.pose.orientation
                        v = msg.twist.twist.linear
                        gt_rows.append([
                            ts_ns,
                            p.x, p.y, p.z,
                            q.w, q.x, q.y, q.z,
                            v.x, v.y, v.z,
                        ])
                    # geometry_msgs/PoseStamped
                    elif hasattr(msg, 'pose') and hasattr(msg.pose, 'position'):
                        p = msg.pose.position
                        q = msg.pose.orientation
                        gt_rows.append([
                            ts_ns,
                            p.x, p.y, p.z,
                            q.w, q.x, q.y, q.z,
                            0.0, 0.0, 0.0,
                        ])
                    # geometry_msgs/TransformStamped  (EuRoC Vicon)
                    elif hasattr(msg, 'transform'):
                        t = msg.transform.translation
                        r = msg.transform.rotation
                        gt_rows.append([
                            ts_ns,
                            t.x, t.y, t.z,
                            r.w, r.x, r.y, r.z,
                            0.0, 0.0, 0.0,
                        ])
                except Exception:
                    continue

    return imu_rows, gt_rows


# ─────────────────────────────────────────────────────────────────────────────
# SQLite fallback extraction
# ─────────────────────────────────────────────────────────────────────────────

def extract_with_sqlite(db3_path: Path):
    """Fallback extractor: raw SQLite + manual CDR parsing.

    Used when rosbags is unavailable or fails. Reads blobs directly from
    the messages table and parses CDR encoding by hand.

    Returns:
        (imu_rows, gt_rows) — lists of parsed row tuples.
    """
    print("ℹ️  Using SQLite fallback parser")
    topics = inspect_bag_sqlite(db3_path)

    print("\n📋 Topics:")
    for name, info in topics.items():
        print(f"   {name}  ({info['type']})  — {info['count']} msgs")

    IMU_CANDS = ['/imu0', '/imu', '/fcu/imu', '/mavros/imu/data_raw', '/mavros/imu/data']
    GT_CANDS  = [
        '/groundtruth', '/ground_truth', '/odometry',
        '/mavros/local_position/odom', '/vicon/pose', '/pose',
        '/vicon/firefly_sbx/firefly_sbx', '/vicon/firefly_sbx',
    ]

    imu_topic = find_best_topic(topics, IMU_CANDS)
    gt_topic  = find_best_topic(topics, GT_CANDS)

    # Auto-detect by type string
    if not imu_topic:
        for name, info in topics.items():
            if 'Imu' in info['type']:
                imu_topic = name
                break
    if not gt_topic:
        for name, info in topics.items():
            if ('Odometry'         in info['type']
                    or 'PoseStamped'    in info['type']
                    or 'TransformStamped' in info['type']):
                gt_topic = name
                break

    if not imu_topic or not gt_topic:
        raise RuntimeError(
            f"Could not detect topics. Found: {list(topics.keys())}\n"
            "Edit IMU_CANDS / GT_CANDS in extract_db3.py to match your topic names."
        )

    conn = sqlite3.connect(str(db3_path))
    cur  = conn.cursor()

    print(f"\n✅ IMU topic: {imu_topic}")
    imu_id   = topics[imu_topic]['id']
    imu_rows = []
    for _, blob in cur.execute(
        "SELECT timestamp, data FROM messages WHERE topic_id=? ORDER BY timestamp",
        (imu_id,)
    ):
        parsed = parse_imu_cdr(bytes(blob))
        if parsed:
            imu_rows.append(list(parsed))

    print(f"✅ GT topic:  {gt_topic}")
    gt_id   = topics[gt_topic]['id']
    gt_type = topics[gt_topic]['type']
    gt_rows = []
    for _, blob in cur.execute(
        "SELECT timestamp, data FROM messages WHERE topic_id=? ORDER BY timestamp",
        (gt_id,)
    ):
        data = bytes(blob)
        if 'Odometry' in gt_type:
            parsed = parse_odometry_cdr(data)
        elif 'TransformStamped' in gt_type:
            parsed = parse_transform_stamped_cdr(data)
        else:
            parsed = parse_pose_stamped_cdr(data)
        if parsed:
            gt_rows.append(list(parsed))

    conn.close()
    return imu_rows, gt_rows


# ─────────────────────────────────────────────────────────────────────────────
# CSV writer
# ─────────────────────────────────────────────────────────────────────────────

def write_csvs(imu_rows: list, gt_rows: list, out_dir: Path) -> bool:
    """Write IMU and ground-truth rows to EuRoC-format CSVs.

    Returns True if row counts look healthy (>= 500 IMU, >= 100 GT).
    """
    out_dir.mkdir(parents=True, exist_ok=True)

    imu_path = out_dir / "imu0_data.csv"
    with open(imu_path, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow([
            '#timestamp [ns]',
            'w_RS_S_x [rad s^-1]', 'w_RS_S_y [rad s^-1]', 'w_RS_S_z [rad s^-1]',
            'a_RS_S_x [m s^-2]',  'a_RS_S_y [m s^-2]',  'a_RS_S_z [m s^-2]',
        ])
        w.writerows(imu_rows)

    gt_path = out_dir / "groundtruth_data.csv"
    with open(gt_path, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow([
            '#timestamp [ns]',
            'p_RS_R_x [m]', 'p_RS_R_y [m]', 'p_RS_R_z [m]',
            'q_RS_w []',    'q_RS_x []',     'q_RS_y []',    'q_RS_z []',
            'v_RS_R_x [m s^-1]', 'v_RS_R_y [m s^-1]', 'v_RS_R_z [m s^-1]',
        ])
        w.writerows(gt_rows)

    print(f"\n✅ {imu_path}  ({len(imu_rows)} rows)")
    print(f"✅ {gt_path}  ({len(gt_rows)} rows)")

    if len(imu_rows) < 500 or len(gt_rows) < 100:
        print("\n⚠️  WARNING: Low row count — CDR parsing may have failed.")
        print("   Run: python src/extract_db3.py --db3 <path> --inspect")
        print("   and paste the output so the parser can be fixed.")
        return False

    print("\n🎉 Extraction successful! CSVs ready for the project.")
    return True


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Extract EuRoC IMU + groundtruth CSVs from a ROS2 .db3 bag."
    )
    parser.add_argument('--db3',     required=True,
                        help='Path to V1_01_easy.db3')
    parser.add_argument('--out',     default='data/euroc/V1_01_easy',
                        help='Output directory for CSVs')
    parser.add_argument('--inspect', action='store_true',
                        help='Just print topics, do not extract')
    args = parser.parse_args()

    db3_path = Path(args.db3)
    out_dir  = Path(args.out)

    if not db3_path.exists():
        raise FileNotFoundError(f"Cannot find: {db3_path}")

    print(f"📂 Input:  {db3_path.resolve()}")
    print(f"📂 Output: {out_dir.resolve()}")

    if args.inspect:
        topics = inspect_bag_sqlite(db3_path)
        print("\n📋 All topics:")
        for name, info in topics.items():
            print(f"  {name}  |  {info['type']}  |  {info['count']} msgs")
        return

    # Try rosbags first; fall back to raw SQLite parser
    try:
        import rosbags  # noqa: F401
        print("✅ rosbags found — using it")
        imu_rows, gt_rows = extract_with_rosbags(db3_path, out_dir)
    except ImportError:
        print("⚠️  rosbags not installed — using SQLite fallback")
        imu_rows, gt_rows = extract_with_sqlite(db3_path)
    except Exception as e:
        print(f"⚠️  rosbags failed ({e}) — trying SQLite fallback")
        imu_rows, gt_rows = extract_with_sqlite(db3_path)

    write_csvs(imu_rows, gt_rows, out_dir)


if __name__ == '__main__':
    main()
