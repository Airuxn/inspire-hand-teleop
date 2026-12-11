from inspire_teleop.cameras import CameraInfo, list_cameras, pick


def fake_devices(tmp_path):
    """sysfs and /dev/v4l/by-id as on the project laptop after a reboot (USB camera first)."""
    sysfs, dev, by_id = tmp_path / "sys", tmp_path / "dev", tmp_path / "by-id"
    by_id.mkdir(parents=True)
    nodes = {
        "video0": ("HD Camera: HD Camera", "0", "usb-Linux_Foundation_HD_Camera_E4"),
        "video1": ("HD Camera: HD Camera", "1", "usb-Linux_Foundation_HD_Camera_E4"),
        "video2": ("Integrated Camera: Integrated C", "0", "usb-SunplusIT_Integrated_Camera"),
        "video3": ("Integrated Camera: Integrated C", "1", "usb-SunplusIT_Integrated_Camera"),
    }
    for node, (name, index, stable) in nodes.items():
        (sysfs / node).mkdir(parents=True)
        (sysfs / node / "name").write_text(name + "\n")
        (sysfs / node / "index").write_text(index + "\n")
        (dev / node).parent.mkdir(exist_ok=True)
        (dev / node).touch()
        (by_id / f"{stable}-video-index{index}").symlink_to(dev / node)
    return sysfs, by_id


def test_only_image_nodes_are_listed_with_their_stable_names(tmp_path):
    sysfs, by_id = fake_devices(tmp_path)
    assert list_cameras(sysfs, by_id) == [
        CameraInfo(0, "HD Camera", "usb-Linux_Foundation_HD_Camera_E4"),
        CameraInfo(2, "Integrated Camera", "usb-SunplusIT_Integrated_Camera"),
    ]
    assert list_cameras(sysfs, by_id)[1].label == "Integrated Camera (video2)"


def test_cameras_without_a_stable_name_or_details_use_their_number(tmp_path):
    (tmp_path / "video5").mkdir()
    (tmp_path / "v4l-subdev0").mkdir()
    assert list_cameras(tmp_path, tmp_path / "missing") == [CameraInfo(5, "video5", "video5")]


def test_without_any_camera_listed_the_first_number_is_tried(tmp_path):
    assert list_cameras(tmp_path, tmp_path) == [CameraInfo(0, "Camera", "video0")]


def test_the_remembered_camera_is_picked_wherever_it_is_now():
    hd, webcam = CameraInfo(0, "HD Camera", "usb-hd"), CameraInfo(2, "Integrated", "usb-int")
    assert pick([hd, webcam], "usb-int") == webcam
    assert pick([hd, webcam], "unplugged") == hd, "the first one when it is gone"
    assert pick([hd, webcam], None, avoid=0) == webcam
    assert pick([hd, webcam], "usb-hd", avoid=0) == webcam, "never the tracking camera"
    assert pick([hd], None, avoid=0) is None
