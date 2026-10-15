# activation functions
#
# rectified linear: ReLU(x) = max(0, x)
# gaussian error linear
# hyperbolic tangent (tanh)
# sigmoid
# softmax
#
# activation functions take weighted sum of inputs (plus a bias term) and yield scaled output signal
#
# this maps input into bounded or scaled range
# this introduces non-linearality into the output function
# this controls how sensitive a nueron is to changes in input
#
# each neuron has an activation function associated with it
# each hidden layer is typically made up of neurons that all use the same activation function
# so for example, one layer would use all sigmoid and the other all tanh activation functions
#
# input layer > hidden layers > output layer

class Network
    def initialize(layers)
        @layers = layers
    end

    def feed_forward(input_values)
        output_values = input_values

        @layers.each do |layer|
            output_values = layer.feed_forward(output_values)
        end

        return output_values
    end
    
    def calculate_mean_squared_error(given_output_values, true_output_values)
        raise "Given output value count does not match true output value count." \
            unless given_output_values.length == true_output_values.length

        squared_error_sum = 0.0

        given_output_values.each_with_index do |given_output_value, index|
            error = true_output_values[index] - given_output_value

            squared_error_sum += error ** 2
        end

        return squared_error_sum / given_output_values.length
    end
end

class Layer
    def initialize(neurons)
        @neurons = neurons
    end

    def feed_forward(input_values)
        output_values = []

        @neurons.each do |neuron|
            output_values << neuron.feed_forward(input_values)
        end

        return output_values
    end
end

class InputLayer
    def initialize(input_values)
        @input_values = input_values
    end
end

class Neuron
    def initialize(weights, bias, activation_function)
        @weights = weights
        @bias = bias
        @activation_function = activation_function
    end
    
    def adjust_weights_and_bias(input_values, delta, learning_rate)
        @weights.each_with_index do |weight, index|
            @weights[index] = weight - (learning_rate * delta * input_values[index])
        end
        
        @bias = @bias - (learning_rate * delta)
    end
    
    def calculate_delta(true_output_value)
        error = @output_value - true_output_value

        return error * find_activation_derivative(@signal)
    end
    
    def find_activation_derivative(signal)
        case @activation_function
        
        when :relu
            if signal > 0
                return 1.0
            else
                return 0.0
            end

        when :gelu
            epsilon = 0.00001

            return (rectify_smoothly(signal + epsilon) - rectify_smoothly(signal - epsilon)) / (2.0 * epsilon)

        when :sigmoid
            activated_signal = logisticize(signal)

            return activated_signal * (1.0 - activated_signal)

        when :tanh
            activated_signal = squash_symmetrically(signal)

            return 1.0 - (activated_signal ** 2)

        else
            raise "No activation function found."
        end
    end

    def feed_forward(input_values)
        raise "Input count does not match weight count." \
            unless input_values.length == @weights.length

        scaled_terms = scale(input_values)

        @signal = sum(scaled_terms)

        @signal = translate(@signal)

        @output_value = activate(@signal)
        
        return @output_value
    end

    private

    def activate(signal)
        case @activation_function
        when :relu
            return rectify_linearly(signal)
        when :gelu
            return rectify_smoothly(signal)
        when :sigmoid
            return logisticize(signal)
        when :tanh
            return squash_symmetrically(signal)
        else
            raise "No activation function found under given index."
        end
    end

    def sum(scaled_terms)
        running_term_sum = 0

        scaled_terms.each do |term|
            running_term_sum += term
        end

        return running_term_sum
    end

    def scale(input_values)
        scaled_terms = []

        input_values.each_with_index do |term, index|
            scaled_terms << term * @weights[index]
        end

        return scaled_terms
    end

    def translate(signal)
        translated_term = signal + @bias

        return translated_term
    end

    # ReLU
    def rectify_linearly(input_value)
        output_value = input_value

        if input_value < 0
            output_value = 0
        end

        return output_value
    end

    # GELU
    def rectify_smoothly(input_value)
        output_value = input_value * 0.5 * (1.0 + Math.erf(input_value / Math.sqrt(2.0)))

        return output_value
    end

    # sigmoid
    def logisticize(input_value)
        output_value = 1.0 / (1.0 + Math.exp(-input_value))

        return output_value
    end

    # hyperbolic_tangent
    def squash_symmetrically(input_value)
        output_value = Math.tanh(input_value)

        return output_value
    end
end

# softmax
# def softly_maximize(input_value)
#     ## output_value =
#
#     return output_value
# end
