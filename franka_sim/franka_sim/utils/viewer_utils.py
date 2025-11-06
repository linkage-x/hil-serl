import time
from typing import Dict, List, Optional, Sequence

import cv2
import mujoco
import mujoco.viewer

class DualMujocoViewer:
    """Display two Mujoco camera views using OpenCV windows.

    MuJoCo's native viewer does not reliably support multiple windows in a single
    process, so we render off-screen and display the frames with OpenCV instead.
    """

    def __init__(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        camera_ids: Optional[Sequence[int]] = None,
        key_callback=None,
        window_names: Optional[Sequence[str]] = None,
        width: Optional[int] = None,
        height: Optional[int] = None,
        refresh_hz: float = 60.0,
        enable_interactive: bool = True,
        interactive_kwargs: Optional[Dict] = None,
    ):
        self.model = model
        self.data = data
        self.key_callback = key_callback
        default_width = int(getattr(self.model.vis.global_, "offwidth", 0)) or 640
        default_height = int(getattr(self.model.vis.global_, "offheight", 0)) or 480
        self.width = int(width) if width is not None else default_width
        self.height = int(height) if height is not None else default_height

        if self.model.vis.global_.offwidth < self.width:
            self.model.vis.global_.offwidth = self.width
        if self.model.vis.global_.offheight < self.height:
            self.model.vis.global_.offheight = self.height
        self._refresh_dt = 1.0 / refresh_hz if refresh_hz else 0.0
        self.enable_interactive = enable_interactive
        self.interactive_kwargs = interactive_kwargs or {}
        self._interactive_viewer = None

        # determine which cameras to render
        if camera_ids is None:
            num_cams = getattr(self.model, "ncam", 0)
            camera_ids = list(range(min(2, num_cams))) if num_cams else [None, None]
        if len(camera_ids) == 1:
            camera_ids = list(camera_ids) * 2
        self.camera_ids: List[Optional[int]] = list(camera_ids)

        if window_names is None:
            window_names = [
                f"camera_{cam if cam is not None else idx}"
                for idx, cam in enumerate(self.camera_ids)
            ]
        if len(window_names) != len(self.camera_ids):
            raise ValueError("window_names must match number of cameras.")
        self.window_names: List[str] = list(window_names)

        self._renderers = [
            mujoco.Renderer(self.model, width=self.width, height=self.height)
            for _ in self.camera_ids
        ]
        self._running = False
        self._last_render_ts = 0.0
        self._windows_open = False

    def __enter__(self):
        self.launch()
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()

    def launch(self):
        for name in self.window_names:
            cv2.namedWindow(name, cv2.WINDOW_AUTOSIZE)
        self._windows_open = True

        if self.enable_interactive:
            viewer_kwargs = dict(
                show_left_ui=False,
                show_right_ui=False,
            )
            viewer_kwargs.update(self.interactive_kwargs)
            if self.key_callback is not None:
                viewer_kwargs.setdefault("key_callback", self.key_callback)
            self._interactive_viewer = mujoco.viewer.launch_passive(
                self.model,
                self.data,
                **viewer_kwargs,
            )

        self._running = True
        self._last_render_ts = 0.0

    def is_running(self):
        if not self._running:
            return False
        visible = [
            cv2.getWindowProperty(name, cv2.WND_PROP_VISIBLE)
            for name in self.window_names
        ]
        windows_ok = all(prop >= 1 for prop in visible)

        interactive_ok = True
        if self.enable_interactive and self._interactive_viewer is not None:
            interactive_ok = self._interactive_viewer.is_running()

        self._running = self._running and windows_ok and interactive_ok
        if not self._running:
            self.close()
        return self._running

    def sync(self):
        if not self._running:
            return

        if self._refresh_dt and self._last_render_ts > 0:
            dt = time.time() - self._last_render_ts
            if dt < self._refresh_dt:
                time.sleep(self._refresh_dt - dt)

        if (
            self.enable_interactive
            and self._interactive_viewer is not None
            and self._interactive_viewer.is_running()
        ):
            self._interactive_viewer.sync()

        for renderer, cam_id, window_name in zip(
            self._renderers, self.camera_ids, self.window_names
        ):
            if cam_id is not None:
                renderer.update_scene(self.data, camera=cam_id)
            else:
                renderer.update_scene(self.data)
            frame = renderer.render()
            # Renderer returns RGB uint8; OpenCV expects BGR.
            frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
            cv2.imshow(window_name, frame_bgr)

        key = cv2.waitKey(1) & 0xFF
        if key in (27, ord("q")):
            self._running = False
        elif key != 255 and self.key_callback is not None:
            self.key_callback(key)

        self._last_render_ts = time.time()
        if not self._running:
            self.close()

    def close(self):
        if not self._running:
            if self._windows_open:
                for name in self.window_names:
                    cv2.destroyWindow(name)
                cv2.waitKey(1)
                self._windows_open = False
            if self.enable_interactive and self._interactive_viewer is not None:
                self._interactive_viewer.close()
                self._interactive_viewer = None
            return

        self._running = False
        if self._windows_open:
            for name in self.window_names:
                cv2.destroyWindow(name)
            cv2.waitKey(1)
            self._windows_open = False
        if self.enable_interactive and self._interactive_viewer is not None:
            self._interactive_viewer.close()
            self._interactive_viewer = None
