class Neuron:
    def __init__(self, weights, bias):
        self.weights = weights
        self.bias = bias

    def forward(self, inputs):
        output = self.bias
        for i in range(len(inputs)):
            output += inputs[i] * self.weights[i]
        return output


class Layer:
    def __init__(self, neurons):
        self.neurons = neurons

    def forward(self, inputs):
        outputs = []
        for neuron in self.neurons:
            outputs.append(neuron.forward(inputs))
        return outputs
        
        
inputs = [1, 2, 3]

first_neuron = Neuron(weights=[1, 1, 1], bias=1)
second_neuron = Neuron(weights=[2, 2, 2], bias=2)
third_neuron = Neuron(weights=[3, 3, 3], bias=3)

layer = Layer(neurons=[first_neuron, second_neuron, third_neuron])

layer_output = layer.forward(inputs)

print(layer_output)
