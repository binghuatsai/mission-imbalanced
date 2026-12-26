"""Start / stop helpers shared by the robot nodes (tray_level_node, b4_node, drive_profile).

【中文導讀】為什麼需要這個檔案：
ROS 2 Humble 預設的 Ctrl+C 處理會「先關掉 ROS，再把 KeyboardInterrupt 丟給程式」，所以程式收尾時
已經送不出任何訊息。偏偏原廠底盤（odom_publisher_node.py）沒有逾時保護：它會一直照最後一次的 cmd_vel 跑。
兩個加起來 = 按了 Ctrl+C，車子還在走。
這裡改成不用 ROS 的訊號處理、自己接 Ctrl+C / SIGTERM / SIGHUP，收尾（停車、回 home）做完才關 ROS。
（程式被 kill -9 或當掉時這裡也救不了，所以另外還有 cmd_vel_guard.py。）
"""
import signal
import time

import rclpy

SIGNALS = (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)


def _raise_interrupt(signum, frame):
    raise KeyboardInterrupt


def run_node(make_node, cleanup=None):
    """rclpy.init -> make_node() -> spin; on exit call cleanup(node) while ROS still works."""
    from rclpy.executors import ExternalShutdownException
    from rclpy.signals import SignalHandlerOptions
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    for s in SIGNALS:
        signal.signal(s, _raise_interrupt)
    node = None
    try:
        node = make_node()
        rclpy.spin(node)
    except (KeyboardInterrupt, SystemExit, ExternalShutdownException):
        pass
    finally:                                  # 任何例外也會走到這裡：先停車再說
        for s in SIGNALS:
            signal.signal(s, signal.SIG_IGN)  # 收尾途中再按一次 Ctrl+C 不要打斷它
        if node is not None:
            if cleanup is not None:
                cleanup(node)
            time.sleep(0.3)                   # 讓最後的訊息真的送出去
            node.destroy_node()
        rclpy.try_shutdown()


def wait_for_subscriber(node, pub, what, timeout=5.0):
    """Block until somebody listens on pub; a message sent before that is silently lost.

    中文：publisher 剛建立時還沒和對方連上，這時送的訊息會直接不見。home pose 要是這樣漏掉，
    5 秒後的控制指令（30 ms 走完）就會讓手臂從別的姿勢瞬間甩過去。"""
    t0 = time.monotonic()
    while pub.get_subscription_count() == 0:
        if time.monotonic() - t0 > timeout:
            raise RuntimeError(f'nobody listens on {what}: is controller.launch.py running?')
        time.sleep(0.05)
    time.sleep(0.2)
