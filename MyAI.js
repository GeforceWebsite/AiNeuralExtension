
(function (Scratch) {
    "use strict";

    class MyAI {
        getInfo() {
            return {
                id: "myai",
                name: "My AI",
                color1: "#3978C5",
                color2: "#285B9B",
                color3: "#194477",

                blocks: [
                    {
                        opcode: "calculateNeuron",
                        blockType: Scratch.BlockType.REPORTER,
                        text: "calculate neuron x1 [X1] x2 [X2] w1 [W1] w2 [W2] bias [BIAS]",
                        arguments: {
                            X1: { type: Scratch.ArgumentType.NUMBER, defaultValue: 1 },
                            X2: { type: Scratch.ArgumentType.NUMBER, defaultValue: 1 },
                            W1: { type: Scratch.ArgumentType.NUMBER, defaultValue: 1 },
                            W2: { type: Scratch.ArgumentType.NUMBER, defaultValue: 1 },
                            BIAS: { type: Scratch.ArgumentType.NUMBER, defaultValue: 0 }
                        }
                    },
                    {
                        opcode: "relu",
                        blockType: Scratch.BlockType.REPORTER,
                        text: "ReLU [X]",
                        arguments: {
                            X: { type: Scratch.ArgumentType.NUMBER, defaultValue: 0 }
                        }
                    },
                    {
                        opcode: "sigmoid",
                        blockType: Scratch.BlockType.REPORTER,
                        text: "sigmoid [X]",
                        arguments: {
                            X: { type: Scratch.ArgumentType.NUMBER, defaultValue: 0 }
                        }
                    },
                    {
                        opcode: "tanh",
                        blockType: Scratch.BlockType.REPORTER,
                        text: "tanh [X]",
                        arguments: {
                            X: { type: Scratch.ArgumentType.NUMBER, defaultValue: 0 }
                        }
                    },
                    {
                        opcode: "calculateLayer",
                        blockType: Scratch.BlockType.REPORTER,
                        text: "calculate layer inputs [INPUTS] weights [WEIGHTS] biases [BIASES] activation [ACTIVATION]",
                        arguments: {
                            INPUTS: { type: Scratch.ArgumentType.STRING, defaultValue: "[1,2]" },
                            WEIGHTS: { type: Scratch.ArgumentType.STRING, defaultValue: "[[1,1]]" },
                            BIASES: { type: Scratch.ArgumentType.STRING, defaultValue: "[0]" },
                            ACTIVATION: { type: Scratch.ArgumentType.STRING, defaultValue: "relu" }
                        }
                    },
                    {
                        opcode: "calculateNetwork",
                        blockType: Scratch.BlockType.REPORTER,
                        text: "calculate network inputs [INPUTS] layers [LAYERS]",
                        arguments: {
                            INPUTS: { type: Scratch.ArgumentType.STRING, defaultValue: "[1,2]" },
                            LAYERS: { type: Scratch.ArgumentType.STRING, defaultValue: "[]" }
                        }
                    },
                    {
                        opcode: "calculateMSE",
                        blockType: Scratch.BlockType.REPORTER,
                        text: "calculate MSE target [TARGET] prediction [PREDICTION]",
                        arguments: {
                            TARGET: { type: Scratch.ArgumentType.STRING, defaultValue: "[1]" },
                            PREDICTION: { type: Scratch.ArgumentType.STRING, defaultValue: "[0]" }
                        }
                    },
                    {
                        opcode: "calculateMAE",
                        blockType: Scratch.BlockType.REPORTER,
                        text: "calculate MAE target [TARGET] prediction [PREDICTION]",
                        arguments: {
                            TARGET: { type: Scratch.ArgumentType.STRING, defaultValue: "[1]" },
                            PREDICTION: { type: Scratch.ArgumentType.STRING, defaultValue: "[0]" }
                        }
                    },
                    {
                        opcode: "calculateMSEDerivative",
                        blockType: Scratch.BlockType.REPORTER,
                        text: "calculate MSE derivative target [TARGET] prediction [PREDICTION]",
                        arguments: {
                            TARGET: { type: Scratch.ArgumentType.STRING, defaultValue: "[1]" },
                            PREDICTION: { type: Scratch.ArgumentType.STRING, defaultValue: "[0]" }
                        }
                    },
                    {
                        opcode: "calculateMAEDerivative",
                        blockType: Scratch.BlockType.REPORTER,
                        text: "calculate MAE derivative target [TARGET] prediction [PREDICTION]",
                        arguments: {
                            TARGET: { type: Scratch.ArgumentType.STRING, defaultValue: "[1]" },
                            PREDICTION: { type: Scratch.ArgumentType.STRING, defaultValue: "[0]" }
                        }
                    },
                    {
                        opcode: "calculateBackpropagation",
                        blockType: Scratch.BlockType.REPORTER,
                        text: "calculate backpropagation inputs [INPUTS] layers [LAYERS] target [TARGET]",
                        arguments: {
                            INPUTS: { type: Scratch.ArgumentType.STRING, defaultValue: "[1]" },
                            LAYERS: { type: Scratch.ArgumentType.STRING, defaultValue: "[]" },
                            TARGET: { type: Scratch.ArgumentType.STRING, defaultValue: "[1]" }
                        }
                    },
                    {
                        opcode: "trainNetwork",
                        blockType: Scratch.BlockType.REPORTER,
                        text: "train network inputs [INPUTS] layers [LAYERS] target [TARGET] learning rate [RATE]",
                        arguments: {
                            INPUTS: { type: Scratch.ArgumentType.STRING, defaultValue: "[1]" },
                            LAYERS: { type: Scratch.ArgumentType.STRING, defaultValue: "[]" },
                            TARGET: { type: Scratch.ArgumentType.STRING, defaultValue: "[1]" },
                            RATE: { type: Scratch.ArgumentType.NUMBER, defaultValue: 0.01 }
                        }
                    },
                    {
                        opcode: "trainDataset",
                        blockType: Scratch.BlockType.REPORTER,
                        text: "train dataset layers [LAYERS] examples [EXAMPLES] epochs [EPOCHS] learning rate [RATE]",
                        arguments: {
                            LAYERS: { type: Scratch.ArgumentType.STRING, defaultValue: "[]" },
                            EXAMPLES: {
                                type: Scratch.ArgumentType.STRING,
                                defaultValue: '[{"inputs":[1],"target":[2]}]'
                            },
                            EPOCHS: { type: Scratch.ArgumentType.NUMBER, defaultValue: 10 },
                            RATE: { type: Scratch.ArgumentType.NUMBER, defaultValue: 0.01 }
                        }
                    }
                ]
            };
        }

        // --------------------------------------------------
        // JSON AND VALIDATION HELPERS
        // --------------------------------------------------

        // Converts JSON text into JavaScript data.
        parseJSON(value, name) {
            try {
                return JSON.parse(value);
            } catch (error) {
                throw new Error(name + " must contain valid JSON.");
            }
        }

        // Makes sure an array contains finite numbers.
        numberArray(value, name) {
            if (!Array.isArray(value) || value.length === 0) {
                throw new Error(name + " must be a non-empty number array.");
            }

            for (const number of value) {
                if (typeof number !== "number" || !Number.isFinite(number)) {
                    throw new Error(name + " must contain only finite numbers.");
                }
            }

            return value;
        }

        // Checks every layer and its dimensions.
        validateLayers(layers, inputCount) {
            if (!Array.isArray(layers) || layers.length === 0) {
                throw new Error("Layers must be a non-empty array.");
            }

            let expectedInputs = inputCount;

            for (let layerIndex = 0; layerIndex < layers.length; layerIndex++) {
                const layer = layers[layerIndex];

                if (!layer || typeof layer !== "object") {
                    throw new Error("Layer " + layerIndex + " is invalid.");
                }

                if (!Array.isArray(layer.weights) || layer.weights.length === 0) {
                    throw new Error("Layer " + layerIndex + " needs weights.");
                }

                if (!Array.isArray(layer.biases) ||
                    layer.biases.length !== layer.weights.length) {
                    throw new Error(
                        "Layer " + layerIndex +
                        " has an incorrect number of biases."
                    );
                }

                const activation = layer.activation || "none";

                if (!["none", "linear", "relu", "sigmoid", "tanh"].includes(activation)) {
                    throw new Error("Unsupported activation: " + activation);
                }

                for (let neuron = 0; neuron < layer.weights.length; neuron++) {
                    const weights = layer.weights[neuron];

                    if (!Array.isArray(weights) || weights.length !== expectedInputs) {
                        throw new Error(
                            "Layer " + layerIndex + " neuron " + neuron +
                            " has the wrong number of weights."
                        );
                    }

                    for (const weight of weights) {
                        if (typeof weight !== "number" || !Number.isFinite(weight)) {
                            throw new Error("Weights must be finite numbers.");
                        }
                    }

                    if (typeof layer.biases[neuron] !== "number" ||
                        !Number.isFinite(layer.biases[neuron])) {
                        throw new Error("Biases must be finite numbers.");
                    }
                }

                // The next layer receives one input per neuron in this layer.
                expectedInputs = layer.weights.length;
            }

            return true;
        }

        // --------------------------------------------------
        // ACTIVATION FUNCTIONS
        // --------------------------------------------------

        // Applies an activation function to a value.
        activate(value, activation) {
            switch (activation || "none") {
                case "relu":
                    return Math.max(0, value);

                case "sigmoid":
                    // This form avoids overflow for very negative inputs.
                    if (value >= 0) {
                        return 1 / (1 + Math.exp(-value));
                    } else {
                        const exp = Math.exp(value);
                        return exp / (1 + exp);
                    }

                case "tanh":
                    return Math.tanh(value);

                case "none":
                case "linear":
                    return value;

                default:
                    throw new Error("Unknown activation: " + activation);
            }
        }

        // Calculates the derivative of an activation function.
        activationDerivative(z, output, activation) {
            switch (activation || "none") {
                case "relu":
                    return z > 0 ? 1 : 0;

                case "sigmoid":
                    return output * (1 - output);

                case "tanh":
                    return 1 - output * output;

                case "none":
                case "linear":
                    return 1;

                default:
                    throw new Error("Unknown activation: " + activation);
            }
        }

        // --------------------------------------------------
        // FORWARD PROPAGATION
        // --------------------------------------------------

        // Calculates the outputs of one layer.
        layerForward(inputs, weights, biases, activation) {
            this.numberArray(inputs, "Inputs");

            if (!Array.isArray(weights) || weights.length === 0) {
                throw new Error("Weights must be a non-empty array.");
            }

            if (!Array.isArray(biases) || biases.length !== weights.length) {
                throw new Error("Bias count must match neuron count.");
            }

            const outputs = [];

            for (let neuron = 0; neuron < weights.length; neuron++) {
                if (!Array.isArray(weights[neuron]) ||
                    weights[neuron].length !== inputs.length) {
                    throw new Error("The number of weights must match the inputs.");
                }

                let z = biases[neuron];

                for (let i = 0; i < inputs.length; i++) {
                    z += inputs[i] * weights[neuron][i];
                }

                outputs.push(this.activate(z, activation));
            }

            return outputs;
        }

        // Runs inputs through every layer in the network.
        forward(inputs, layers) {
            this.numberArray(inputs, "Inputs");
            this.validateLayers(layers, inputs.length);

            let current = inputs.slice();

            for (const layer of layers) {
                current = this.layerForward(
                    current,
                    layer.weights,
                    layer.biases,
                    layer.activation || "none"
                );
            }

            return current;
        }

        // Runs forward propagation and saves the intermediate values
        // that backpropagation will need later.
        forwardWithCache(inputs, layers) {
            this.numberArray(inputs, "Inputs");
            this.validateLayers(layers, inputs.length);

            const activations = [inputs.slice()];
            const zValues = [];

            let current = inputs.slice();

            for (const layer of layers) {
                const layerZ = [];
                const layerOutputs = [];
                const activation = layer.activation || "none";

                for (let neuron = 0; neuron < layer.weights.length; neuron++) {
                    let z = layer.biases[neuron];

                    for (let i = 0; i < current.length; i++) {
                        z += current[i] * layer.weights[neuron][i];
                    }

                    layerZ.push(z);
                    layerOutputs.push(this.activate(z, activation));
                }

                zValues.push(layerZ);
                activations.push(layerOutputs);
                current = layerOutputs;
            }

            return {
                predictions: current,
                activations,
                zValues
            };
        }

        // --------------------------------------------------
        // LOSS FUNCTIONS
        // --------------------------------------------------

        // Calculates mean squared error.
        mse(target, prediction) {
            this.numberArray(target, "Target");
            this.numberArray(prediction, "Prediction");

            if (target.length !== prediction.length) {
                throw new Error("Target and prediction sizes must match.");
            }

            let total = 0;

            for (let i = 0; i < target.length; i++) {
                const difference = prediction[i] - target[i];
                total += difference * difference;
            }

            return total / target.length;
        }

        // Calculates mean absolute error.
        mae(target, prediction) {
            this.numberArray(target, "Target");
            this.numberArray(prediction, "Prediction");

            if (target.length !== prediction.length) {
                throw new Error("Target and prediction sizes must match.");
            }

            let total = 0;

            for (let i = 0; i < target.length; i++) {
                total += Math.abs(prediction[i] - target[i]);
            }

            return total / target.length;
        }

        // Calculates the derivative of MSE for each output.
        mseDerivative(target, prediction) {
            this.numberArray(target, "Target");
            this.numberArray(prediction, "Prediction");

            if (target.length !== prediction.length) {
                throw new Error("Target and prediction sizes must match.");
            }

            return prediction.map((value, i) =>
                (2 * (value - target[i])) / target.length
            );
        }

        // Calculates the derivative of MAE for each output.
        maeDerivative(target, prediction) {
            this.numberArray(target, "Target");
            this.numberArray(prediction, "Prediction");

            if (target.length !== prediction.length) {
                throw new Error("Target and prediction sizes must match.");
            }

            return prediction.map((value, i) => {
                const difference = value - target[i];

                if (difference > 0) return 1 / target.length;
                if (difference < 0) return -1 / target.length;

                return 0;
            });
        }

        // --------------------------------------------------
        // BACKPROPAGATION
        // --------------------------------------------------

        // Calculates gradients for all weights and biases.
        backpropagation(inputs, layers, target) {
            this.numberArray(target, "Target");

            const cache = this.forwardWithCache(inputs, layers);
            const predictions = cache.predictions;

            if (target.length !== predictions.length) {
                throw new Error("Target size must match network output size.");
            }

            const layerCount = layers.length;
            const deltas = new Array(layerCount);

            // Calculate the output layer's error.
            const last = layerCount - 1;
            deltas[last] = [];

            const outputLayer = layers[last];
            const outputActivation = outputLayer.activation || "none";

            for (let neuron = 0; neuron < predictions.length; neuron++) {
                const lossDerivative =
                    (2 * (predictions[neuron] - target[neuron])) /
                    predictions.length;

                const derivative = this.activationDerivative(
                    cache.zValues[last][neuron],
                    predictions[neuron],
                    outputActivation
                );

                deltas[last][neuron] = lossDerivative * derivative;
            }

            // Work backward through the hidden layers.
            for (let layerIndex = last - 1; layerIndex >= 0; layerIndex--) {
                const layer = layers[layerIndex];
                const nextLayer = layers[layerIndex + 1];
                const activation = layer.activation || "none";

                deltas[layerIndex] = [];

                for (let neuron = 0; neuron < layer.weights.length; neuron++) {
                    let error = 0;

                    for (let nextNeuron = 0;
                        nextNeuron < nextLayer.weights.length;
                        nextNeuron++) {

                        error += nextLayer.weights[nextNeuron][neuron] *
                            deltas[layerIndex + 1][nextNeuron];
                    }

                    const derivative = this.activationDerivative(
                        cache.zValues[layerIndex][neuron],
                        cache.activations[layerIndex + 1][neuron],
                        activation
                    );

                    deltas[layerIndex][neuron] = error * derivative;
                }
            }

            // Calculate the gradient for each weight and bias.
            const weightGradients = [];
            const biasGradients = [];

            for (let layerIndex = 0; layerIndex < layerCount; layerIndex++) {
                const layerWeightGradients = [];
                const layerBiasGradients = [];
                const previousOutputs = cache.activations[layerIndex];

                for (let neuron = 0;
                    neuron < layers[layerIndex].weights.length;
                    neuron++) {

                    const neuronGradients = [];

                    for (let inputIndex = 0;
                        inputIndex < previousOutputs.length;
                        inputIndex++) {

                        neuronGradients.push(
                            deltas[layerIndex][neuron] *
                            previousOutputs[inputIndex]
                        );
                    }

                    layerWeightGradients.push(neuronGradients);
                    layerBiasGradients.push(deltas[layerIndex][neuron]);
                }

                weightGradients.push(layerWeightGradients);
                biasGradients.push(layerBiasGradients);
            }

            return {
                predictions,
                loss: this.mse(target, predictions),
                weightGradients,
                biasGradients
            };
        }

        // --------------------------------------------------
        // GRADIENT DESCENT AND TRAINING
        // --------------------------------------------------

        // Makes a separate copy of the network.
        copyLayers(layers) {
            return JSON.parse(JSON.stringify(layers));
        }

        // Trains on one input and target pair.
        trainOne(inputs, layers, target, learningRate) {
            if (typeof learningRate !== "number" ||
                !Number.isFinite(learningRate) ||
                learningRate < 0) {
                throw new Error(
                    "Learning rate must be a finite, nonnegative number."
                );
            }

            const result = this.backpropagation(inputs, layers, target);
            const updatedLayers = this.copyLayers(layers);

            // Move every weight and bias in the direction that reduces loss.
            for (let layerIndex = 0;
                layerIndex < updatedLayers.length;
                layerIndex++) {

                for (let neuron = 0;
                    neuron < updatedLayers[layerIndex].weights.length;
                    neuron++) {

                    for (let weightIndex = 0;
                        weightIndex < updatedLayers[layerIndex].weights[neuron].length;
                        weightIndex++) {

                        updatedLayers[layerIndex].weights[neuron][weightIndex] -=
                            learningRate *
                            result.weightGradients[layerIndex][neuron][weightIndex];
                    }

                    updatedLayers[layerIndex].biases[neuron] -=
                        learningRate *
                        result.biasGradients[layerIndex][neuron];
                }
            }

            // Reject invalid values instead of silently keeping a broken network.
            this.validateLayers(updatedLayers, inputs.length);

            return {
                updatedLayers,
                predictions: result.predictions,
                loss: result.loss,
                weightGradients: result.weightGradients,
                biasGradients: result.biasGradients,
                learningRate
            };
        }

        // Measures average loss across the dataset without training.
        evaluateDataset(layers, examples) {
            let totalLoss = 0;

            for (const example of examples) {
                const prediction = this.forward(example.inputs, layers);
                totalLoss += this.mse(example.target, prediction);
            }

            return totalLoss / examples.length;
        }

        // Checks the training examples before training begins.
        validateDataset(layers, examples) {
            if (!Array.isArray(examples) || examples.length === 0) {
                throw new Error("Examples must be a non-empty array.");
            }

            for (let i = 0; i < examples.length; i++) {
                const example = examples[i];

                if (!example || typeof example !== "object") {
                    throw new Error("Example " + i + " is invalid.");
                }

                this.numberArray(
                    example.inputs,
                    "Example " + i + " inputs"
                );

                this.numberArray(
                    example.target,
                    "Example " + i + " target"
                );

                const prediction = this.forward(example.inputs, layers);

                if (prediction.length !== example.target.length) {
                    throw new Error(
                        "Example " + i +
                        " target size does not match the network output."
                    );
                }
            }
        }

        // Trains through a dataset for several epochs.
        // An epoch is one complete pass through all examples.
        trainOnDataset(layers, examples, epochs, learningRate) {
            if (!Number.isInteger(epochs) || epochs < 1 || epochs > 10000) {
                throw new Error(
                    "Epochs must be a whole number from 1 to 10000."
                );
            }

            if (typeof learningRate !== "number" ||
                !Number.isFinite(learningRate) ||
                learningRate < 0) {
                throw new Error(
                    "Learning rate must be a finite, nonnegative number."
                );
            }

            if (!Array.isArray(examples) || examples.length === 0) {
                throw new Error("Examples must be a non-empty array.");
            }

            // Train a copy. The supplied original layers are not modified.
            let currentLayers = this.copyLayers(layers);

            // Validate every example before starting.
            this.validateDataset(currentLayers, examples);

            const initialLoss = this.evaluateDataset(
                currentLayers,
                examples
            );

            const lossHistory = [];

            // Repeat the complete dataset for each epoch.
            for (let epoch = 0; epoch < epochs; epoch++) {
                // Update the network once for every example.
                for (const example of examples) {
                    const result = this.trainOne(
                        example.inputs,
                        currentLayers,
                        example.target,
                        learningRate
                    );

                    currentLayers = result.updatedLayers;
                }

                // Measure loss after all updates in this epoch.
                const epochLoss = this.evaluateDataset(
                    currentLayers,
                    examples
                );

                if (!Number.isFinite(epochLoss)) {
                    throw new Error("Training produced an invalid loss.");
                }

                lossHistory.push(epochLoss);
            }

            return {
                trainedLayers: currentLayers,
                epochs,
                learningRate,
                examplesTrained: examples.length * epochs,
                initialLoss,
                finalLoss: lossHistory[lossHistory.length - 1],
                lossHistory
            };
        }

        // --------------------------------------------------
        // RESULT AND ERROR HANDLING
        // --------------------------------------------------

        // Gives Scratch JSON text, including useful errors if something fails.
        report(callback) {
            try {
                return JSON.stringify(callback());
            } catch (error) {
                return JSON.stringify({
                    error: error.message || "An unknown error occurred."
                });
            }
        }

        // --------------------------------------------------
        // SCRATCH BLOCK FUNCTIONS
        // --------------------------------------------------

        // Basic neuron calculation.
        calculateNeuron(args) {
            const x1 = Number(args.X1);
            const x2 = Number(args.X2);
            const w1 = Number(args.W1);
            const w2 = Number(args.W2);
            const bias = Number(args.BIAS);

            return x1 * w1 + x2 * w2 + bias;
        }

        // ReLU activation block.
        relu(args) {
            return Math.max(0, Number(args.X));
        }

        // Sigmoid activation block.
        sigmoid(args) {
            const x = Number(args.X);

            if (x >= 0) {
                return 1 / (1 + Math.exp(-x));
            }

            const exp = Math.exp(x);
            return exp / (1 + exp);
        }

        // Tanh activation block.
        tanh(args) {
            return Math.tanh(Number(args.X));
        }

        // Calculates one layer.
        calculateLayer(args) {
            return this.report(() => {
                const inputs = this.numberArray(
                    this.parseJSON(args.INPUTS, "Inputs"),
                    "Inputs"
                );

                const weights = this.parseJSON(
                    args.WEIGHTS,
                    "Weights"
                );

                const biases = this.parseJSON(
                    args.BIASES,
                    "Biases"
                );

                return this.layerForward(
                    inputs,
                    weights,
                    biases,
                    args.ACTIVATION
                );
            });
        }

        // Calculates a complete network.
        calculateNetwork(args) {
            return this.report(() => {
                const inputs = this.parseJSON(
                    args.INPUTS,
                    "Inputs"
                );

                const layers = this.parseJSON(
                    args.LAYERS,
                    "Layers"
                );

                return this.forward(inputs, layers);
            });
        }

        // Calculates MSE.
        calculateMSE(args) {
            return this.report(() => {
                const target = this.parseJSON(
                    args.TARGET,
                    "Target"
                );

                const prediction = this.parseJSON(
                    args.PREDICTION,
                    "Prediction"
                );

                return this.mse(target, prediction);
            });
        }

        // Calculates MAE.
        calculateMAE(args) {
            return this.report(() => {
                const target = this.parseJSON(
                    args.TARGET,
                    "Target"
                );

                const prediction = this.parseJSON(
                    args.PREDICTION,
                    "Prediction"
                );

                return this.mae(target, prediction);
            });
        }

        // Calculates the MSE derivative.
        calculateMSEDerivative(args) {
            return this.report(() => {
                const target = this.parseJSON(
                    args.TARGET,
                    "Target"
                );

                const prediction = this.parseJSON(
                    args.PREDICTION,
                    "Prediction"
                );

                return this.mseDerivative(target, prediction);
            });
        }

        // Calculates the MAE derivative.
        calculateMAEDerivative(args) {
            return this.report(() => {
                const target = this.parseJSON(
                    args.TARGET,
                    "Target"
                );

                const prediction = this.parseJSON(
                    args.PREDICTION,
                    "Prediction"
                );

                return this.maeDerivative(target, prediction);
            });
        }

        // Calculates gradients using backpropagation.
        calculateBackpropagation(args) {
            return this.report(() => {
                const inputs = this.parseJSON(
                    args.INPUTS,
                    "Inputs"
                );

                const layers = this.parseJSON(
                    args.LAYERS,
                    "Layers"
                );

                const target = this.parseJSON(
                    args.TARGET,
                    "Target"
                );

                return this.backpropagation(
                    inputs,
                    layers,
                    target
                );
            });
        }

        // Trains the network on one example.
        trainNetwork(args) {
            return this.report(() => {
                const inputs = this.parseJSON(
                    args.INPUTS,
                    "Inputs"
                );

                const layers = this.parseJSON(
                    args.LAYERS,
                    "Layers"
                );

                const target = this.parseJSON(
                    args.TARGET,
                    "Target"
                );

                const learningRate = Number(args.RATE);

                return this.trainOne(
                    inputs,
                    layers,
                    target,
                    learningRate
                );
            });
        }

        // Trains the network on multiple examples and epochs.
        trainDataset(args) {
            return this.report(() => {
                const layers = this.parseJSON(
                    args.LAYERS,
                    "Layers"
                );

                const examples = this.parseJSON(
                    args.EXAMPLES,
                    "Examples"
                );

                const epochs = Number(args.EPOCHS);
                const learningRate = Number(args.RATE);

                return this.trainOnDataset(
                    layers,
                    examples,
                    epochs,
                    learningRate
                );
            });
        }
    }

    Scratch.extensions.register(new MyAI());
})(Scratch);
