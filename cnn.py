from lineGen import Line
import numpy as np

# I decided to rewrite this program using loops instead of numpy functionalites, so it meets requirements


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
        img_h, img_w = image.shape
        is_filter = isinstance(filter, Filter)
        f_h, f_w = filter.data.shape if is_filter else filter

        out_h = (img_h - f_h) // stride + 1
        out_w = (img_w - f_w) // stride + 1
        output = np.zeros((out_h, out_w), dtype=np.float32)

        for i in range(out_h):
            for j in range(out_w):
                start_i = i * stride
                start_j = j * stride

                total = 0.0
                for ki in range(f_h):
                    for kj in range(f_w):
                        pixel = image[start_i + ki, start_j + kj]
                        if is_filter:
                            total += pixel * filter.data[ki, kj]
                        else:
                            total += pixel

                output[i, j] = total if is_filter else total / (f_h * f_w)

        return output

    def ReLU(self, image: np.ndarray) -> np.ndarray:
        h, w = image.shape
        output = np.zeros((h, w), dtype=np.float32)
        for i in range(h):
            for j in range(w):
                val = image[i, j]
                output[i, j] = val if val > 0.0 else 0.0
        return output

    def run(self, image: np.ndarray) -> str:
        flat = []
        for f in self.filters:
            convolution = self.filter_pass(image, f, stride=1)
            activation = self.ReLU(convolution)
            pooling = self.filter_pass(activation, (2, 2), stride=2)

            p_h, p_w = pooling.shape
            for i in range(p_h):
                for j in range(p_w):
                    flat.append(float(pooling[i, j]))

        channel_size = len(flat) // 4
        scores = [0.0, 0.0, 0.0, 0.0]
        for c in range(4):
            start = c * channel_size
            for k in range(start, start + channel_size):
                scores[c] += flat[k]

        best_idx = 0
        for c in range(1, 4):
            if scores[c] > scores[best_idx]:
                best_idx = c

        return self.labels[best_idx]

    def draw(self, arr: np.ndarray) -> None:
        for row in arr:
            print(" ".join("#" if pixel > 0 else "." for pixel in row))


line = Line(30, 6, 0, 2)
cnn = Cnn()
cnn.draw(line.image)
print("Prediction:", cnn.run(line.image))
