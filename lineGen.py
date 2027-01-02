import math
import numpy as np
import matplotlib.pyplot as plt
import os

class Point:
    def __init__(self, x, y, vector_to_next=None, thickness=1, alpha=255):
        self.x = x
        self.y = y
        self.vector_to_next = vector_to_next
        self.thickness = thickness
        self.alpha = alpha

class Line:
    def __init__(
        self,
        angle,
        size=6,
        x_offset=0,
        y_offset=0,
        thickness=1,
        bend_start=0,
        bend_end=0,
        sharp_start=0,
        sharp_end=0, ) -> None:

        self.image = np.zeros((18, 18), dtype=np.float32)
        self.angle = angle
        self.size = size
        self.bend_start = bend_start
        self.bend_end = bend_end
        self.thickness = thickness
        self.sharp_start = sharp_start
        self.sharp_end = sharp_end

        self.center_x = 8 + x_offset
        self.center_y = 8 - y_offset

        self.calculate_all_pixels()

    def create_spine_point(self, x, y, next_point, thickness):
        if thickness <= 1:
            return Point(x, y, None, thickness=thickness)

        dir = self.calculate_direction(x, y, next_point.x, next_point.y)
        return Point(x, y, dir, thickness=thickness)

    def create_spine_base(self, base_angle, bend, sharp):
        angle_plus = base_angle + bend
        x = self.center_x + self.size * math.cos(math.radians(angle_plus))
        y = self.center_y + self.size * math.sin(math.radians(angle_plus))
        base_thickness = 1 if sharp > 0 else self.thickness
        return Point(x, y, thickness=base_thickness)

    def create_spine_half(self, base_angle, bend, isStart: bool):
        half_spine = []
        sharp = self.sharp_start if isStart else self.sharp_end

        base = self.create_spine_base(base_angle, bend, sharp)
        half_spine.append(base)

        step = 0.5
        i = self.size - step
        while i > 0:
            t = i / self.size
            angle_plus = base_angle + bend * t
            x = self.center_x + i * math.cos(math.radians(angle_plus))
            y = self.center_y + i * math.sin(math.radians(angle_plus))

            dist_from_tip = self.size - i
            if sharp > 0 and dist_from_tip < sharp:
                ratio = dist_from_tip / sharp
                point_thickness = 1 + (self.thickness - 1) * ratio
            else:
                point_thickness = self.thickness

            base = self.create_spine_point(x, y, base, point_thickness)
            half_spine.append(base)
            i = i - step

        if self.thickness > 1 and len(half_spine) > 1:
            half_spine[0].vector_to_next = half_spine[1].vector_to_next
        return half_spine

    def create_spine(self):
        spine = self.create_spine_half(self.angle, self.bend_end, isStart=False)

        center_point = self.create_spine_point(self.center_x, self.center_y, spine[-1], self.thickness)
        spine.append(center_point)

        spine.extend(self.create_spine_half(self.angle + 180, self.bend_start, isStart=True))
        return spine

    def calculate_direction(self, point_x, point_y, next_x, next_y):
        dx = next_x - point_x
        dy = next_y - point_y
        length = math.hypot(dx, dy)
        if length == 0:
            return (0, 0)
        return (dx / length, dy / length)

    def calculate_all_pixels(self):
        spine = self.create_spine()
        output = []

        for p in spine:
            if p.thickness <= 1 or p.vector_to_next is None:
                output.append([round(p.x), round(p.y)])
                continue

            vx, vy = p.vector_to_next
            nx, ny = -vy, vx

            half = (p.thickness - 1) / 2.0

            t = -half
            while t <= half:
                px = round(p.x + nx * t)
                py = round(p.y + ny * t)
                output.append([px, py])
                t += 0.5

        output = np.array(output, dtype=int)
        valid = (
            (output[:, 0] >= 0)
            & (output[:, 0] < 18)
            & (output[:, 1] >= 0)
            & (output[:, 1] < 18)
        )
        output = output[valid]

        self.image[output[:, 1], output[:, 0]] = 1
        return self.image

    def draw(self):
        for row in self.image:
            print(" ".join("#" if val > 0 else "." for val in row))

line = Line(
    angle=20,
    size=7,
    thickness=2,
    bend_start=15,
    bend_end=25,
    sharp_start=3,
    sharp_end=4,
)

plt.figure(figsize=(5, 5))
plt.imshow(line.image, cmap="binary")
# grid lines
plt.xticks(np.arange(-0.5, 18, 1))
plt.yticks(np.arange(-0.5, 18, 1))
plt.grid(color="gray", linewidth=1)
# rm sides
plt.tick_params(length=0, labelbottom=False, labelleft=False)

plt.savefig("wynik.png", bbox_inches="tight", pad_inches=0)
os.system("xdg-open wynik.png")

