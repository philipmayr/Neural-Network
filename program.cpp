#include <vector>
#include <stdexcept>
#include <iostream>
#include <string>
#include <algorithm>
#include <random>
#include <limits>
#include <cmath>
#include <chrono>
#include <utility>
#include <cstddef>
#include <fstream>
#include <sstream>

using namespace std;

#define constant const

using real = float;
using counter = size_t;
using signed_counter = int;

enum class ActivationFunction
{
    linear,
    sigmoidal,
    rectified_linear,
    normalized_exponential
};

struct Example
{
    vector<real> pixels;
    vector<real> target_values;
    counter label;
};

vector<Example> load_mnist(constant string & file_name)
{
    ifstream file(file_name);

    if (!file)
        throw runtime_error("Unable to open file: " + file_name);

    vector<Example> examples;

    string line;

    while (getline(file, line))
    {
        stringstream stream(line);
        string field_value;

        Example example;

        // Label
        getline(stream, field_value, ',');

        example.label = stoi(field_value);

        if (example.label > 9)
            throw runtime_error("Invalid label.");

        // One-hot target vector
        example.target_values.assign(10, 0.01f);
        example.target_values[example.label] = 0.99f;

        // Pixels
        example.pixels.reserve(784);

        while (getline(stream, field_value, ','))
        {
            constant real pixel_value = stof(field_value);

            // Normalize to [0,1]
            example.pixels.push_back(pixel_value / 255.0f);
        }

        if (example.pixels.size() != 784)
            throw runtime_error("Expected 784 pixels, got " + to_string(example.pixels.size()));

        examples.push_back(move(example));
    }

    return examples;
}

counter find_prediction(constant vector<real> & outputs)
{
    counter prediction = 0;

    if (outputs.empty())
        throw runtime_error("No outputs.");

    real maximum_output = outputs[0];

    constant counter output_count = outputs.size();

    for (counter output_index = 1; output_index < output_count; ++output_index)
    {
        if (outputs[output_index] > maximum_output)
        {
            maximum_output = outputs[output_index];
            prediction = output_index;
        }
    }

    return prediction;
}

class MatrixLayer
{
private:
    vector<real> weights;
    vector<real> biases;

    counter input_count;
    counter output_count;

    ActivationFunction activation_function;

    vector<real> input_values;
    vector<real> signals;
    vector<real> output_values;
    vector<real> blames;

public:
    MatrixLayer(constant vector<real> & given_weights, constant vector<real> & given_biases, constant counter given_input_count, constant counter given_output_count, constant ActivationFunction given_activation_function) 
    : weights(given_weights), biases(given_biases), input_count(given_input_count), output_count(given_output_count), activation_function(given_activation_function), signals(output_count, 0.0), output_values(output_count, 0.0), blames(output_count, 0.0)
    {
    }

    static MatrixLayer make_new_random_layer(counter input_count, counter output_count, ActivationFunction activation_function)
    {
        constant real scale = sqrt(2.0f / static_cast<real>(input_count));

        random_device random_device;
        mt19937 generator(random_device());

        uniform_real_distribution<real> distribution(-scale, scale);

        vector<real> weights(input_count * output_count);

        constant counter weight_count = weights.size();

        for (counter weight_index = 0; weight_index < weight_count; ++weight_index)
            weights[weight_index] = distribution(generator);

        vector<real> biases(output_count, 0.0);

        return MatrixLayer(move(weights), move(biases), input_count, output_count, activation_function);
    }

    // Forward Pass

    vector<real> feed_forward(constant vector<real> & given_input_values)
    {
        if (given_input_values.size() != input_count)
            throw runtime_error("Input count mismatch.");

        input_values = given_input_values;

        for (counter output_index = 0; output_index < output_count; ++output_index)
        {
            real signal = biases[output_index];

            constant counter weight_base_index = output_index * input_count;

            for (counter input_index = 0; input_index < input_count; ++input_index)
                signal += weights[weight_base_index + input_index] * given_input_values[input_index];

            signals[output_index] = signal;
        }

        if (activation_function == ActivationFunction::normalized_exponential)
        {
            calculate_normalized_exponential_outputs();

            // real output_sum = 0.0f;

            // for (counter output_index = 0; output_index < output_count; ++output_index)
            //     output_sum += output_values[output_index];

            // cout << output_sum << endl;
        }
        else
            for (counter output_index = 0; output_index < output_count; ++output_index)
                output_values[output_index] = activate(signals[output_index]);

        return output_values;
    }

    // Backpropagation

    void calculate_output_blames(constant vector<real> & true_output_values)
    {
        if (true_output_values.size() != output_count)
            throw runtime_error("Output count mismatch.");
        
        if (activation_function == ActivationFunction::normalized_exponential)
        {
            for (counter output_index = 0; output_index < output_count; ++output_index)
                blames[output_index] =
                    output_values[output_index] - true_output_values[output_index];

            return;
        }

        for (counter output_index = 0; output_index < output_count; ++output_index)
            blames[output_index] = (output_values[output_index] - true_output_values[output_index]) * derive_activation(signals[output_index], output_values[output_index]);
    }

    void calculate_hidden_layer_blames(constant MatrixLayer & next_layer)
    {
        constant vector<real> & next_layer_weights = next_layer.get_weights();

        constant vector<real> & next_layer_blames = next_layer.get_blames();

        constant counter next_layer_output_count = next_layer_blames.size();

        for (counter output_index = 0; output_index < output_count; ++output_index)
        {
            real downstream_blame_sum = 0.0;

            for (counter next_output_index = 0; next_output_index < next_layer_output_count; ++next_output_index)
                downstream_blame_sum += next_layer_blames[next_output_index] * next_layer_weights[next_output_index * output_count + output_index];

            blames[output_index] = derive_activation(signals[output_index], output_values[output_index]) * downstream_blame_sum;
        }
    }

    void adjust_weights_and_biases(constant real learning_rate)
    {
        for (counter output_index = 0; output_index < output_count; ++output_index)
        {
            constant real delta = learning_rate * blames[output_index];

            constant counter weight_base_index = output_index * input_count;

            for (counter input_index = 0; input_index < input_count; ++input_index)
                weights[weight_base_index + input_index] -= delta * input_values[input_index];

            biases[output_index] -= delta;
        }
    }

    // Accessors

    constant vector<real> & get_weights() constant
    {
        return weights;
    }

    constant vector<real> & get_blames() constant
    {
        return blames;
    }

    constant vector<real> & get_output_values() constant
    {
        return output_values;
    }

private:
    real activate(real signal) constant
    {
        switch (activation_function)
        {
            case ActivationFunction::rectified_linear: return signal > 0.0f ? signal : 0.0f;
            case ActivationFunction::sigmoidal: return 1.0f / (1.0f + expf(-signal));
            case ActivationFunction::linear: return signal;
            default: throw runtime_error("Activation not found.");
        }
    }

    real derive_activation(real signal, real output_value) constant
    {
        switch (activation_function)
        {
            case ActivationFunction::linear: return 1.0f;
            case ActivationFunction::sigmoidal: return output_value * (1.0f - output_value);
            case ActivationFunction::rectified_linear: return signal > 0.0f ? 1.0f : 0.0f;
            case ActivationFunction::normalized_exponential: return 1.0f;
            default: throw runtime_error("Derivative not found.");
        }
    }

    void calculate_normalized_exponential_outputs()
    {
        real maximum_signal = *max_element(signals.begin(), signals.end());

        real exponent_sum = 0.0f;

        for (counter output_index = 0; output_index < output_count; ++output_index)
        {
            output_values[output_index] = expf(signals[output_index] - maximum_signal);

            exponent_sum += output_values[output_index];
        }

        for (counter output_index = 0; output_index < output_count; ++output_index)
            output_values[output_index] /= exponent_sum;
    }
};

// Holds the results of a training pass.
struct TrainingResult
{
    // The loss yielded by the network after one training pass.
    real yielded_loss;
    // The output activations yielded by the network after one training pass.
    vector<real> yielded_outputs;
};

class Network
{
private:
    // A Network object is made of MatrixLayer layers. These objects are private to the Network class because it is an implementation detail of Network. 
    vector<MatrixLayer> layers;

public:
    // Construct a new Network object using the layers passed into the given_layers vector<MatrixLayer> parameter.
    // : starts the "member initialization list," which runs before the {} constructor body block. 
    // layers is the class member variable being initialized in the member initialization list. 
    // layers is initialized by copying the content of the given_layers parameter. 
    Network(constant vector<MatrixLayer> & given_layers) : layers(given_layers)
    {
    }

    // The feed_forward method propagates (feeds forward) the network's given input values through the network layer by layer,
    // passing the neural activations of each layer as the inputs to the next layer's neurons,
    // beginning with the first hidden layer and ending with the output layer.

    // vector<real> (vector of reals) arguments are passed by constant reference into given_input_values parameter.  
    // They are marked constant because the feed_forward method need not modify the given input values; it only feeds them unchanged to the first hidden layer. 
    // They are marked by reference (with reference operator &) so the caller's vector object argument is not copied over into the method every time the feed_forward method is called;
    // this binds given_input_values directly to the caller's vector object rather than creating a separate copy, avoiding the cost of copying the entire vector when feed_forward is called.
    vector<real> feed_forward(constant vector<real> & given_input_values)
    {
        // Make a working copy of the given_input_values argument because the activations are transformed at each layer. 
        // This vector is repeatedly replaced with the next layer's activation vector.
        vector<real> output_values = given_input_values;

        // Count number of layers.
        constant counter layer_count = layers.size();

        // Go through the network layer by layer. 
        for (counter layer_index = 0; layer_index < layer_count; ++layer_index)
            // Feed output_values through the layer at layer_index and replace them with the activations (the new output values) yielded by that layer.
            output_values = layers[layer_index].feed_forward(output_values);

        // Return the network's final output activations. 
        return output_values;
    }

    static real calculate_average_squared_loss(constant vector<real> & yielded_output_values, constant vector<real> & true_output_values)
    {
        if (yielded_output_values.size() != true_output_values.size())
            throw runtime_error("Output count mismatch.");

        real running_squared_loss_sum = 0.0;

        constant counter output_count = yielded_output_values.size();

        for (counter output_index = 0; output_index < output_count; ++output_index) 
        {
            constant real true_output_value = true_output_values[output_index];
            constant real yielded_output_value = yielded_output_values[output_index];

            constant real output_loss = true_output_value - yielded_output_value;

            running_squared_loss_sum += output_loss * output_loss;
        }

        constant real average_squared_loss = running_squared_loss_sum / static_cast<real>(output_count);

        return average_squared_loss;
    }

    static real calculate_cross_entropy_loss(constant vector<real> & yielded_output_values, constant vector<real> & true_output_values)
    {
        real loss = 0.0f;

        for (counter output_index = 0; output_index < yielded_output_values.size(); ++output_index)
            loss -= true_output_values[output_index] * logf(max(yielded_output_values[output_index], 1e-7f));

        return loss;
    }

    // Run one training pass using given_input_values as the network's given inputs,
    // true_output_values as the network's expected (true) outputs,
    // and learning_rate as the gradient descent step size.
    TrainingResult run_training_pass(constant vector<real> & given_input_values, constant vector<real> & true_output_values, constant real learning_rate)
    {
        constant vector<real> yielded_output_values = feed_forward(given_input_values);

        constant counter layer_count = layers.size();

        constant counter output_layer_index = layer_count - 1;

        MatrixLayer & output_layer = layers[output_layer_index];

        output_layer.calculate_output_blames(true_output_values);

        for (signed_counter layer_index = static_cast<signed_counter>(layer_count) - 2; layer_index > -1; --layer_index)
            layers[layer_index].calculate_hidden_layer_blames(layers[layer_index + 1]);

        for (counter layer_index = 0; layer_index < layer_count; ++layer_index)
            layers[layer_index].adjust_weights_and_biases(learning_rate);

        // constant real average_squared_loss = calculate_average_squared_loss(yielded_output_values, true_output_values);

        constant real cross_entropy_loss = calculate_cross_entropy_loss(yielded_output_values, true_output_values);

        // return {average_squared_loss, yielded_output_values};
        return {cross_entropy_loss, yielded_output_values};
    }
};

int main()
{
    vector<Example> training_examples = load_mnist("mnist_train.csv");
    vector<Example> test_examples = load_mnist("mnist_test.csv");

    Network network({MatrixLayer::make_new_random_layer(784, 224, ActivationFunction::rectified_linear),
                     MatrixLayer::make_new_random_layer(224, 224, ActivationFunction::rectified_linear),
                     MatrixLayer::make_new_random_layer(224, 10, ActivationFunction::normalized_exponential)
    });

    real learning_rate = 0.005f;
    double best_test_accuracy = 0.0;
    counter stalled_epochs = 0;
    constant real MINIMUM_LEARNING_RATE = 0.00005f;

    cout << "Training examples: " << training_examples.size() << endl;
    cout << "Test examples: " << test_examples.size() << endl;

    mt19937 generator(random_device{}());

    for (counter epoch = 0; epoch < 12; ++epoch)
    {
        shuffle(training_examples.begin(), training_examples.end(), generator);

        auto epoch_start = chrono::high_resolution_clock::now();

        double total_loss = 0.0;
        counter train_correct = 0;

        double epoch_max_output = -numeric_limits<double>::infinity();
        double epoch_min_output = numeric_limits<double>::infinity();

        for (counter example_index = 0; example_index < training_examples.size(); ++example_index)
        {
            Example & example = training_examples[example_index];

            TrainingResult training_result = network.run_training_pass(example.pixels, example.target_values, learning_rate);

            total_loss += training_result.yielded_loss;

            double maximum_output = * max_element(training_result.yielded_outputs.begin(), training_result.yielded_outputs.end());
            double minimum_output = * min_element(training_result.yielded_outputs.begin(), training_result.yielded_outputs.end());

            if (maximum_output > epoch_max_output) epoch_max_output = maximum_output;
            if (minimum_output < epoch_min_output) epoch_min_output = minimum_output;

            counter prediction = find_prediction(training_result.yielded_outputs);

            if (prediction == example.label) ++train_correct;

            if (example_index % 15000 == 0) cout << "Epoch " << epoch << " - " << example_index << "/" << training_examples.size() << endl;
        }

        double train_loss = total_loss / static_cast<double>(training_examples.size());
        double train_accuracy = static_cast<double>(train_correct) / static_cast<double>(training_examples.size());

        counter test_correct = 0;
        double test_loss = 0.0;

        for (constant Example & example : test_examples)
        {
            vector<real> outputs = network.feed_forward(example.pixels);

            counter prediction = find_prediction(outputs);

            if (prediction == example.label) ++test_correct;

            // test_loss += network.calculate_average_squared_loss(outputs, example.target_values);
            test_loss += network.calculate_cross_entropy_loss(outputs, example.target_values);
        }

        test_loss /= static_cast<double>(test_examples.size());

        double test_accuracy = static_cast<double>(test_correct) / static_cast<double>(test_examples.size());

        if (test_accuracy > best_test_accuracy + 0.001)
        {
            best_test_accuracy = test_accuracy;
            stalled_epochs = 0;
        }
        else
        {
            ++stalled_epochs;
        }

        if (stalled_epochs >= 2)
        {
            learning_rate *= 0.5f;

            if (learning_rate < MINIMUM_LEARNING_RATE) learning_rate = MINIMUM_LEARNING_RATE;

            cout << endl;
            cout << "Reducing learning rate to " << learning_rate << endl;
            cout << endl;

            stalled_epochs = 0;
        }

        auto epoch_end = chrono::high_resolution_clock::now();

        double elapsed_seconds = chrono::duration<double>(epoch_end - epoch_start).count();

        cout << endl;
        cout << "Epoch " << epoch << endl;
        cout << "Learning Rate: " << learning_rate << endl;
        cout << "Max output: " << epoch_max_output << endl;
        cout << "Min output: " << epoch_min_output << endl;
        cout << "Train Loss: " << train_loss << endl;
        cout << "Test Loss: " << test_loss << endl;
        cout << "Training Accuracy: " << train_accuracy * 100.0 << "%" << endl;
        cout << "Test Accuracy: " << test_accuracy * 100.0 << "%" << endl;
        cout << "Best Test Accuracy: " << best_test_accuracy * 100.0 << "%" << endl;
        cout << "Stalled Epochs: " << stalled_epochs << endl;
        cout << "Time: " << elapsed_seconds << " seconds" << endl;
        cout << endl;
    }

    return 0;
}