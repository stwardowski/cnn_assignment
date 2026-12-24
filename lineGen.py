import numpy as np
import math


class Line:
    # we use a 2D instead of 3D tensor (18x18x1) because it is just easier
    def __init__(self, angle, size=6, x_offset=0, y_offset=0) -> None:
        self.image = np.zeros((18, 18), dtype=np.float32)
        self.angle = angle
        self.size = size

        # center to middle (9, 9)
        self.center_x = 8 + x_offset
        self.center_y = 8 - y_offset

        self.calculate_all_pixels()

    def calculate_all_pixels(self):
        i = self.size
        output = np.array([(self.center_x, self.center_y)], dtype=int)

        while i > 0:
            dx = i * math.cos(math.radians(self.angle))
            dy = i * math.sin(math.radians(self.angle))

            self.x1 = round(self.center_x + dx)
            self.y1 = round(self.center_y + dy)

            self.x2 = round(self.center_x - dx)
            self.y2 = round(self.center_y - dy)

            output = np.append(output, [(self.x1, self.y1)], axis=0)
            output = np.append(output, [(self.x2, self.y2)], axis=0)
            i = i - 1

        valid = (
            (output[:, 0] >= 0)
            & (output[:, 0] < 18)
            & (output[:, 1] >= 0)
            & (output[:, 1] < 18)
        )
        output = output[valid]

        self.image[output[:, 1], output[:, 0]] = 1
        return self.image
