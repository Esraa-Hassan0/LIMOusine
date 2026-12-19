#!/usr/bin/env python3
"""Shutdown-safe replacement for controller_manager/spawner.

Upstream ROS Noetic's spawner catches ROSException (the base class of
ROSInterruptException) in its startup wait loop without checking
rospy.is_shutdown(). If SIGINT or a duplicate-node shutdown hits before
/clock advances past 0, wait_for_service raises ROSInterruptException
immediately and the spawner spins at 100% CPU spamming "Waiting for /clock".

This script avoids that loop, supports `--test` offline checks without ROS,
and bounds shutdown unloading with a short daemon-thread join.
"""
import argparse
import os
import sys
import threading
import time


def parse_args(argv=None):
    """Parse controller_manager/spawner-compatible CLI arguments."""
    parser = argparse.ArgumentParser(description="Shutdown-safe controller spawner")
    parser.add_argument(
        "--stopped",
        action="store_true",
        help="Load controllers without starting them",
    )
    parser.add_argument(
        "--namespace",
        metavar="ns",
        help="Namespace of the controller_manager services",
    )
    parser.add_argument(
        "--timeout",
        metavar="T",
        type=float,
        default=30.0,
        help="Wall-clock seconds to wait for services (<=0 waits indefinitely)",
    )
    parser.add_argument(
        "--no-timeout",
        action="store_true",
        help="Wait indefinitely for controller_manager services",
    )
    parser.add_argument(
        "--shutdown-timeout",
        help="Deprecated no-op flag kept for upstream CLI compatibility",
    )
    parser.add_argument(
        "--test",
        action="store_true",
        help="Run offline unit tests without ROS",
    )
    parser.add_argument(
        "controllers",
        metavar="controller",
        nargs="*",
        help="Controllers (or YAML files) to load",
    )
    args = parser.parse_args(args=argv)
    if not args.test and not args.controllers:
        parser.error("the following arguments are required: controller")
    return args


def wait_until(
    cond_fn,
    is_shutdown_fn,
    timeout,
    sleep_fn,
    now_fn,
    on_wait_fn=None,
    log_interval=5.0,
    poll_dt=0.2,
):
    """Poll `cond_fn` until True, `is_shutdown_fn` is True, or wall-clock `timeout` expires."""
    deadline = None if timeout is None else (now_fn() + timeout)
    last_log = None
    while not is_shutdown_fn():
        if cond_fn():
            return True
        now = now_fn()
        if deadline is not None and now >= deadline:
            return False
        if on_wait_fn is not None and (last_log is None or (now - last_log) >= log_interval):
            on_wait_fn()
            last_log = now
        step = poll_dt if deadline is None else min(poll_dt, deadline - now)
        sleep_fn(step)
    return False


def _load_controller_names(controller_args, rosparam_mod, yaml_mod):
    names = []
    for item in controller_args:
        if os.path.exists(item):
            with open(item, "r") as fh:
                rosparam_mod.set_param("", fh.read())
            with open(item, "r") as fh:
                data = yaml_mod.safe_load(fh) or {}
            names.extend(data.keys())
        else:
            names.append(item)
    return names


def main(argv=None):
    """Run the shutdown-safe controller spawner."""
    import rosparam
    import rospy
    import yaml
    from controller_manager_msgs.srv import (
        LoadController,
        SwitchController,
        SwitchControllerRequest,
        UnloadController,
    )

    cli_args = rospy.myargv(sys.argv)[1:] if argv is None else argv
    args = parse_args(cli_args)
    if args.shutdown_timeout is not None:
        rospy.logwarn("DEPRECATION warning: --shutdown-timeout has no effect.")

    rospy.init_node("arm_controller_spawner", anonymous=False)

    ns = args.namespace or ""
    if ns and not ns.endswith("/"):
        ns += "/"
    load_srv = ns + "controller_manager/load_controller"
    unload_srv = ns + "controller_manager/unload_controller"
    switch_srv = ns + "controller_manager/switch_controller"

    timeout = None if (args.no_timeout or args.timeout <= 0) else args.timeout
    deadline = None if timeout is None else (time.monotonic() + timeout)

    if rospy.get_param("/use_sim_time", False) and rospy.get_rostime() == rospy.Time(0):
        remaining = None if deadline is None else max(0.0, deadline - time.monotonic())
        clock_ok = wait_until(
            lambda: rospy.get_rostime() != rospy.Time(0),
            rospy.is_shutdown,
            remaining,
            time.sleep,
            time.monotonic,
            on_wait_fn=lambda: rospy.loginfo("Waiting for /clock to be available..."),
            log_interval=5.0,
        )
        if rospy.is_shutdown():
            return 0
        if not clock_ok:
            rospy.logwarn("Controller Spawner timed out waiting for /clock.")
            return 1

    for srv_name in (load_srv, switch_srv, unload_srv):
        last_log = None
        while True:
            if rospy.is_shutdown():
                return 0
            now = time.monotonic()
            if deadline is not None and now >= deadline:
                rospy.logwarn(
                    "Controller Spawner timed out waiting for service %s", srv_name
                )
                return 1
            if last_log is None or (now - last_log) >= 5.0:
                rospy.loginfo("Controller Spawner: Waiting for service %s", srv_name)
                last_log = now
            slice_timeout = 1.0 if deadline is None else min(1.0, max(0.05, deadline - now))
            try:
                rospy.wait_for_service(srv_name, timeout=slice_timeout)
                break
            except rospy.ROSInterruptException:
                return 0
            except rospy.ROSException:
                continue

    load_controller = rospy.ServiceProxy(load_srv, LoadController)
    switch_controller = rospy.ServiceProxy(switch_srv, SwitchController)
    unload_controller = rospy.ServiceProxy(unload_srv, UnloadController)
    loaded = []

    def shutdown():
        if not loaded:
            return

        def _unload():
            rospy.loginfo("Shutting down spawner. Stopping and unloading controllers...")
            try:
                switch_controller([], list(loaded), SwitchControllerRequest.STRICT, False, 0.0)
                for name in reversed(loaded):
                    unload_controller(name)
            except (rospy.ServiceException, rospy.exceptions.ROSException) as exc:
                rospy.logwarn(
                    "Controller Spawner error while taking down controllers: %s", exc
                )

        t = threading.Thread(target=_unload, daemon=True)
        t.start()
        t.join(timeout=1.5)

    rospy.on_shutdown(shutdown)

    controllers = _load_controller_names(args.controllers, rosparam, yaml)
    for name in controllers:
        if rospy.is_shutdown():
            return 0
        rospy.loginfo("Loading controller: %s", name)
        try:
            resp = load_controller(name)
        except (rospy.ServiceException, rospy.exceptions.ROSException) as exc:
            rospy.logerr("Failed to load %s: %s", name, exc)
            return 1
        if resp.ok != 0:
            loaded.append(name)
        else:
            time.sleep(1.0)
            rospy.logerr("Failed to load %s", name)

    rospy.loginfo("Controller Spawner: Loaded controllers: %s", ", ".join(loaded))

    if not args.stopped and loaded and not rospy.is_shutdown():
        try:
            resp = switch_controller(loaded, [], SwitchControllerRequest.STRICT, False, 0.0)
            if resp.ok != 0:
                rospy.loginfo("Started controllers: %s", ", ".join(loaded))
            else:
                rospy.logerr("Failed to start controllers: %s", ", ".join(loaded))
        except (rospy.ServiceException, rospy.exceptions.ROSException) as exc:
            rospy.logerr("Failed to start controllers %s: %s", ", ".join(loaded), exc)
            return 1

    rospy.spin()
    return 0


def _run_tests():
    # 1. Shutdown exits immediately without spinning or reaching timeout.
    t = [0.0]
    sleeps = []
    waits = []
    ok = wait_until(
        lambda: False,
        lambda: len(sleeps) >= 1,
        timeout=120.0,
        sleep_fn=lambda dt: (sleeps.append(dt), t.__setitem__(0, t[0] + dt)),
        now_fn=lambda: t[0],
        on_wait_fn=lambda: waits.append(t[0]),
        log_interval=5.0,
    )
    assert ok is False and len(sleeps) == 1 and len(waits) == 1

    # 2. Immediate shutdown before first poll returns False with zero sleeps/logs.
    sleeps2, waits2 = [], []
    ok2 = wait_until(
        lambda: False,
        lambda: True,
        timeout=10.0,
        sleep_fn=lambda dt: sleeps2.append(dt),
        now_fn=lambda: 0.0,
        on_wait_fn=lambda: waits2.append(1),
    )
    assert ok2 is False and sleeps2 == [] and waits2 == []

    # 3. Wall-clock timeout expires cleanly and throttles wait logs every 5 s.
    t = [0.0]
    waits = []
    ok3 = wait_until(
        lambda: False,
        lambda: False,
        timeout=12.0,
        sleep_fn=lambda dt: t.__setitem__(0, t[0] + dt),
        now_fn=lambda: t[0],
        on_wait_fn=lambda: waits.append(round(t[0], 3)),
        log_interval=5.0,
        poll_dt=0.2,
    )
    assert ok3 is False and abs(t[0] - 12.0) < 1e-6
    assert len(waits) == 3 and waits[0] == 0.0 and waits[1] >= 5.0 and waits[2] >= 10.0, waits

    # 4. Condition becoming True before timeout succeeds.
    t = [0.0]
    waits = []
    ok4 = wait_until(
        lambda: t[0] >= 1.0,
        lambda: False,
        timeout=10.0,
        sleep_fn=lambda dt: t.__setitem__(0, t[0] + dt),
        now_fn=lambda: t[0],
        on_wait_fn=lambda: waits.append(t[0]),
        log_interval=5.0,
        poll_dt=0.2,
    )
    assert ok4 is True and abs(t[0] - 1.0) < 1e-6 and len(waits) == 1

    # 5. CLI flag compatibility check.
    parsed = parse_args(["--timeout", "120", "joint_state_controller", "joint1_position_controller"])
    assert parsed.timeout == 120.0 and not parsed.stopped and len(parsed.controllers) == 2

    print("controller_spawner ok")


if __name__ == "__main__":
    if "--test" in sys.argv[1:]:
        _run_tests()
    else:
        sys.exit(main())
