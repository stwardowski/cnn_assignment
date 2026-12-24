from lineGen import Line
import numpy as np


class Filter:
    def __init__(self, arr) -> None:
        self.data = np.array(arr, dtype=np.float32)


class Cnn:
    def __init__(self) -> None:
        self.labels = ["vertical", "horizontal", "backslash", "slash"]
        self.filters = [
            Filter([[-1, 2, -1], [-1, 2, -1], [-1, 2, -1]]),
            Filter([[-1, -1, -1], [2, 2, 2], [-1, -1, -1]]),
            Filter([[2, -1, -1], [-1, 2, -1], [-1, -1, 2]]),
            Filter([[-1, -1, 2], [-1, 2, -1], [2, -1, -1]]),
        ]

    def filter_pass(self, image: np.ndarray, filter, stride: int = 1) -> np.ndarray:
        is_filter = isinstance(filter, Filter)
        f_h, f_w = filter.data.shape if is_filter else filter

        windows = np.lib.stride_tricks.sliding_window_view(image, (f_h, f_w))[
            ::stride, ::stride
        ]

        if is_filter:
            return np.sum(windows * filter.data, axis=(2, 3))
        return np.mean(windows, axis=(2, 3))

    def ReLU(self, image: np.ndarray) -> np.ndarray:
        return np.maximum(0.0, image)

    def run(self, image: np.ndarray) -> str:
        pooled = []
        for f in self.filters:
            convolution = self.filter_pass(image, f, stride=1)
            activation = self.ReLU(convolution)
            pooling = self.filter_pass(activation, (2, 2), stride=2)
            pooled.append(pooling.flatten())

        flat = np.concatenate(pooled)

        channel_size = flat.size // 4
        fc_weights = np.kron(
            np.eye(4, dtype=np.float32), np.ones((1, channel_size), dtype=np.float32)
        )

        scores = fc_weights @ flat
        best_idx = int(np.argmax(scores))
        return self.labels[best_idx]

    def draw(self, arr: np.ndarray) -> None:
        for row in arr:
            print(" ".join("#" if pixel > 0 else "." for pixel in row))


line = Line(30, 6, 0, 2)
cnn = Cnn()
cnn.draw(line.image)
print("Prediction:", cnn.run(line.image))
