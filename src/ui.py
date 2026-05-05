import config
import math
from ursina import (
    Button,
    Entity,
    Text,
    color,
    destroy,
    scene,
    time,
)


def make_title() -> tuple[Text, Text]:
    title = Text(
        text="PROBABILISTIC VEHICLE TRACKING",
        position=(-0.85, 0.46),
        scale=1.5,
        color=color.rgb(*config.theme_title),
        background=True,
        background_color=color.rgba(*config.theme_panel, 230),
    )
    subtitle = Text(
        text="Cross-Scene AI Re-Identification Without License Plates",
        position=(-0.85, 0.42),
        scale=0.9,
        color=color.rgb(*config.theme_text),
        background=True,
        background_color=color.rgba(*config.theme_panel, 200),
    )
    return title, subtitle


def make_mode_indicator() -> Text:
    return Text(
        text="",
        position=(0.55, 0.46),
        scale=0.9,
        color=color.rgb(*config.theme_accent),
    )


class IntersectionNode(Button):
    def __init__(self, name: str, node_id: str, x: float, y: float, on_select):
        super().__init__(
            parent=scene,
            model="circle",
            color=color.rgba(*config.theme_node, 240),
            highlight_color=color.rgba(255, 255, 255, 255),
            pressed_color=color.rgba(*config.theme_node_dim, 255),
            scale=0.28,
            position=(x, y, -0.1),
            on_click=lambda: on_select(node_id),
        )
        self.node_id = node_id
        self._base_scale = 0.28
        self._glow = Entity(
            parent=self,
            model="circle",
            color=color.rgba(*config.theme_node, 100),
            scale=1.6,
            z=0.02,
        )
        self._ring = Entity(
            parent=self,
            model="circle",
            color=color.rgba(*config.theme_node, 0),
            scale=2.2,
            z=0.03,
        )
        self._label = Text(
            text=f"{node_id}  {name}",
            parent=self,
            scale=8,
            y=1.4,
            z=-0.01,
            origin=(0, 0),
            color=color.rgb(*config.theme_title),
            background=True,
            background_color=color.rgba(*config.theme_panel, 230),
        )
        self._selected = False

    def set_selected(self, value: bool) -> None:
        self._selected = value
        self.color = (
            color.rgba(*config.theme_accent, 250)
            if value
            else color.rgba(*config.theme_node, 240)
        )

    def update(self):
        pulse = 0.5 + 0.5 * math.sin(time.time() * 3.0)
        self._glow.color = color.rgba(*config.theme_node, int(70 + 80 * pulse))
        self._glow.scale = 1.5 + 0.25 * pulse
        if self._selected:
            self._ring.color = color.rgba(*config.theme_accent, int(120 + 100 * pulse))
            self._ring.scale = 2.0 + 0.4 * pulse
        else:
            self._ring.color = color.rgba(0, 0, 0, 0)


class ProbabilityLine(Entity):
    def __init__(self, start, end, probability: float, label: str):
        thickness = max(0.05, 0.25 * probability)
        alpha = int(80 + 170 * probability)
        rgb = config.theme_cyan if probability >= 0.3 else config.theme_dim_cyan
        dx = end[0] - start[0]
        dy = end[1] - start[1]
        length = math.sqrt(dx * dx + dy * dy)
        angle = math.degrees(math.atan2(dy, dx))
        midpoint = ((start[0] + end[0]) / 2, (start[1] + end[1]) / 2, -0.05)
        super().__init__(
            parent=scene,
            model="quad",
            color=color.rgba(*rgb, alpha),
            position=midpoint,
            scale=(length, thickness, 1),
            rotation_z=angle,
        )
        self._rgb = rgb
        self._text = Text(
            text=label,
            parent=scene,
            position=(midpoint[0], midpoint[1] + 0.25, -0.08),
            scale=6,
            origin=(0, 0),
            color=color.rgb(*config.theme_text),
            background=True,
            background_color=color.rgba(*config.theme_panel, 220),
        )
        self._life = 0.0
        self._max_life = 6.0
        self._fade_after = 4.0
        self._base_alpha = alpha

    def update(self):
        self._life += time.dt
        if self._life > self._max_life:
            destroy(self._text)
            destroy(self)
            return
        if self._life > self._fade_after:
            t = (self._life - self._fade_after) / (self._max_life - self._fade_after)
            self.color = color.rgba(*self._rgb, int(self._base_alpha * (1 - t)))


class DetailPanel:
    def __init__(self, ui_parent):
        self._bg = Entity(
            parent=ui_parent,
            model="quad",
            color=color.rgba(*config.theme_panel, 235),
            scale=(0.32, 0.4),
            position=(0.55, 0, 0),
            enabled=False,
        )
        self._text = Text(
            text="",
            parent=self._bg,
            scale=4,
            origin=(0, 0),
            color=color.rgb(*config.theme_text),
            position=(0, 0, -0.01),
        )

    def show(self, lines: list[str]) -> None:
        self._text.text = "\n".join(lines)
        self._bg.enabled = True

    def hide(self) -> None:
        self._bg.enabled = False
