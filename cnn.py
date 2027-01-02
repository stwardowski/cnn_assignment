from lineGen import Line
import numpy as np


class Filter:
    def __init__(self, arr) -> None:
        self.data = np.array(arr, dtype=np.float32)

class Cnn:
    def __init__(self) -> None:
        self.labels = ["vertical", "horizontal", "slash", "backslash"]

        self.filters = [
            Filter([[-1, 2, -1], [-1, 2, -1], [-1, 2, -1]]),
            Filter([[-1, -1, -1], [2, 2, 2], [-1, -1, -1]]),
            Filter([[-1, -1, 2], [-1, 2, -1], [2, -1, -1]]),
            Filter([[2, -1, -1], [-1, 2, -1], [-1, -1, 2]])
        ]

# --- Funcitons for sliding window opertions ---
    def window_pass(self, image, size_h, size_w, stride, kernel=None):
        h, w = image.shape

        out_h = (h - size_h) // stride + 1
        out_w = (w - size_w) // stride + 1

        output = np.zeros((out_h, out_w), dtype=np.float32)

        for i in range(out_h):
            for j in range(out_w):

                total = 0.0
                for ki in range(size_h):
                    for kj in range(size_w):
                        pixel = image[i * stride + ki, j * stride + kj]
                        if kernel is not None:
                            total += pixel * kernel[ki, kj]
                        else:
                            total += pixel
                output[i, j] = total
        return output

    def filter_pass(self, image, filters, stride=1):
        num_filters = len(filters)
        output = []

        for f in range(num_filters):
            feature_map = self.window_pass(image, filters[f].data.shape[0],filters[f].data.shape[1], stride, filters[f].data)
            output.append(feature_map)
        return output

    def pooling(self, image, size=2, stride=2):
        output = self.window_pass(image, size, size, stride)
        h, w = output.shape

        for i in range(h):
            for j in range(w):
                output[i, j] /= size * size
        return output



# --- Activation ---
    def ReLU(self, image):
        h, w = image.shape
        output = np.zeros((h, w), dtype=np.float32)

        for i in range(h):
            for j in range(w):
                val = image[i, j]
                output[i, j] = val if val > 0.0 else 0.0

        return output

# --- flat ---
    def flatten(self, images):
        flat = []

        for image in images:
            h, w = image.shape
            for i in range(h):
                for j in range(w):
                    flat.append(float(image[i, j]))

        return np.array(flat, dtype=np.float32)



# --- FC ---
    def fully_connected(self, inputs, weights, biases):
        num_inputs = len(inputs)
        num_outputs = len(weights)

        output = np.zeros(num_outputs, dtype=np.float32)

        for neuron in range(num_outputs):
            total = biases[neuron]
            for i in range(num_inputs):
                total += inputs[i] * weights[neuron, i]

            output[neuron] = total

        return output

    def create_weights(self, input_size, output_size):
        weights = np.zeros((output_size, input_size), dtype=np.float32)

        channel_size = input_size // output_size

        for neuron in range(output_size):
            for i in range(neuron * channel_size, (neuron + 1) * channel_size):
                weights[neuron, i] = 1.0
        return weights



# --- whole cnn run ---
    def run(self, image):
        convolution = self.filter_pass(image, self.filters)
        activation = []
        pooled = []

        for feature_map in convolution:
            relu_map = self.ReLU(feature_map)
            activation.append(relu_map)
            pool_map = self.pooling(relu_map)
            pooled.append(pool_map)

        flat = self.flatten(pooled)
        weights = self.create_weights(len(flat), len(self.labels))
        biases = np.zeros(len(self.labels), dtype=np.float32)
        scores = self.fully_connected(flat, weights, biases)

        best = np.argmax(scores)

        return {
            "convolution": convolution,
            "activation": activation,
            "pooling": pooled,
            "flatten": flat,
            "scores": scores,
            "prediction": self.labels[best]
        }


# --- drawing in the terminal ---
    def draw(self, arr):
        for row in arr:
            print(" ".join("#" if pixel > 0 else "." for pixel in row))

# --- main ---
line = Line(35, 7, 3, 2, 2, 15, 10, 4, 0)
cnn = Cnn()
cnn.draw(line.image)

result = cnn.run(line.image)

print("\nPrediction:", result["prediction"])
print("Scores:", result["scores"])

print("\nIntermediate feature maps:")

for name in ["convolution", "activation", "pooling"]:
    print(name, result[name][0].data.shape)
    for feature_map in result[name]:
        cnn.draw(feature_map)
