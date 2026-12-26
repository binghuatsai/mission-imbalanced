import sys, csv
import rosbag2_py
from rclpy.serialization import deserialize_message
from rosidl_runtime_py.utilities import get_message
bag, out = sys.argv[1], sys.argv[2]
r = rosbag2_py.SequentialReader()
r.open(rosbag2_py.StorageOptions(uri=bag, storage_id='sqlite3'), rosbag2_py.ConverterOptions('cdr', 'cdr'))
types = {t.name: get_message(t.type) for t in r.get_all_topics_and_types()}
files = {}
while r.has_next():
    topic, data, t = r.read_next()
    m = deserialize_message(data, types[topic])
    name = topic.strip('/').replace('/', '_')
    if name not in files:
        f = open(f'{out}/{name}.csv', 'w', newline=''); w = csv.writer(f)
        w.writerow(['t', 'ax', 'ay', 'az', 'wx', 'wy', 'wz'] if 'imu' in name else ['t', 'roll', 'pitch'])
        files[name] = (f, w)
    w = files[name][1]
    if 'imu' in name:
        a, g = m.linear_acceleration, m.angular_velocity
        w.writerow([t * 1e-9, a.x, a.y, a.z, g.x, g.y, g.z])
    else:
        w.writerow([t * 1e-9, m.vector.x, m.vector.y])
for f, _ in files.values():
    f.close()
print('ok', list(files))
