
(function (Scratch) {
    'use strict';

    // ==================================================
    // MY AI - MASTER EXTENSION
    // VERSION 0.5D
    //
    // NEW:
    // Gradient descent and parameter updates.
    //
    // All previous blocks are preserved.
    // ==================================================

    class MyAI {

        getInfo() {
            return {
                id: 'myai',
                name: 'My AI',

                blocks: [
                    {
                        opcode: 'calculateNeuron',
                        blockType: Scratch.BlockType.REPORTER,
                        text: 'calculate neuron x1 [X1] x2 [X2] w1 [W1] w2 [W2] bias [BIAS]',
                        arguments: {
                            X1: { type: Scratch.ArgumentType.NUMBER, defaultValue: 2 },
                            X2: { type: Scratch.ArgumentType.NUMBER, defaultValue: 3 },
                            W1: { type: Scratch.ArgumentType.NUMBER, defaultValue: 0.5 },
                            W2: { type: Scratch.ArgumentType.NUMBER, defaultValue: 0.2 },
                            BIAS: { type: Scratch.ArgumentType.NUMBER, defaultValue: 0.1 }
                        }
                    },

                    {
                        opcode: 'relu',
                        blockType: Scratch.BlockType.REPORTER,
                        text: 'ReLU [X]',
                        arguments: {
                            X: { type: Scratch.ArgumentType.NUMBER, defaultValue: 2 }
                        }
                    },
                    {
                        opcode: 'sigmoid',
                        blockType: Scratch.BlockType.REPORTER,
                        text: 'sigmoid [X]',
                        arguments: {
                            X: { type: Scratch.ArgumentType.NUMBER, defaultValue: 2 }
                        }
                    },
                    {
                        opcode: 'tanh',
                        blockType: Scratch.BlockType.REPORTER,
                        text: 'tanh [X]',
                        arguments: {
                            X: { type: Scratch.ArgumentType.NUMBER, defaultValue: 2 }
                        }
                    },

                    {
                        opcode: 'calculateLayer',
                        blockType: Scratch.BlockType.REPORTER,
                        text: 'calculate layer inputs [INPUTS] weights [WEIGHTS] biases [BIASES] activation [ACTIVATION]',
                        arguments: {
                            INPUTS: { type: Scratch.ArgumentType.STRING, defaultValue: '[2,3]' },
                            WEIGHTS: { type: Scratch.ArgumentType.STRING, defaultValue: '[[0.5,0.2],[0.1,0.4],[-0.3,0.8]]' },
                            BIASES: { type: Scratch.ArgumentType.STRING, defaultValue: '[0.1,0,0.2]' },
                            ACTIVATION: { type: Scratch.ArgumentType.STRING, menu: 'ACTIVATION_MENU' }
                        }
                    },

                    {
                        opcode: 'calculateNetwork',
                        blockType: Scratch.BlockType.REPORTER,
                        text: 'calculate network inputs [INPUTS] layers [LAYERS]',
                        arguments: {
                            INPUTS: { type: Scratch.ArgumentType.STRING, defaultValue: '[2,3]' },
                            LAYERS: {
                                type: Scratch.ArgumentType.STRING,
                                defaultValue: '[{"weights":[[0.5,0.2],[0.1,0.4],[-0.3,0.8]],"biases":[0.1,0,0.2],"activation":"ReLU"},{"weights":[[0.2,0.4,-0.5],[-0.3,0.1,0.6]],"biases":[0.05,-0.2],"activation":"none"}]'
                            }
                        }
                    },

                    {
                        opcode: 'calculateMSE',
                        blockType: Scratch.BlockType.REPORTER,
                        text: 'calculate MSE target [TARGET] prediction [PREDICTION]',
                        arguments: {
                            TARGET: { type: Scratch.ArgumentType.STRING, defaultValue: '[0,1]' },
                            PREDICTION: { type: Scratch.ArgumentType.STRING, defaultValue: '[-0.05,0.63]' }
                        }
                    },

                    {
                        opcode: 'calculateMAE',
                        blockType: Scratch.BlockType.REPORTER,
                        text: 'calculate MAE target [TARGET] prediction [PREDICTION]',
                        arguments: {
                            TARGET: { type: Scratch.ArgumentType.STRING, defaultValue: '[0,1]' },
                            PREDICTION: { type: Scratch.ArgumentType.STRING, defaultValue: '[-0.05,0.63]' }
                        }
                    },

                    {
                        opcode: 'calculateMSEDerivative',
                        blockType: Scratch.BlockType.REPORTER,
                        text: 'calculate MSE derivative target [TARGET] prediction [PREDICTION]',
                        arguments: {
                            TARGET: { type: Scratch.ArgumentType.STRING, defaultValue: '[10,20]' },
                            PREDICTION: { type: Scratch.ArgumentType.STRING, defaultValue: '[6,25]' }
                        }
                    },

                    {
                        opcode: 'calculateMAEDerivative',
                        blockType: Scratch.BlockType.REPORTER,
                        text: 'calculate MAE derivative target [TARGET] prediction [PREDICTION]',
                        arguments: {
                            TARGET: { type: Scratch.ArgumentType.STRING, defaultValue: '[10,20]' },
                            PREDICTION: { type: Scratch.ArgumentType.STRING, defaultValue: '[6,25]' }
                        }
                    },

                    {
                        opcode: 'calculateBackpropagation',
                        blockType: Scratch.BlockType.REPORTER,
                        text: 'calculate backpropagation inputs [INPUTS] layers [LAYERS] target [TARGET]',
                        arguments: {
                            INPUTS: { type: Scratch.ArgumentType.STRING, defaultValue: '[2]' },
                            LAYERS: {
                                type: Scratch.ArgumentType.STRING,
                                defaultValue: '[{"weights":[[3]],"biases":[0],"activation":"none"},{"weights":[[2]],"biases":[0],"activation":"none"}]'
                            },
                            TARGET: { type: Scratch.ArgumentType.STRING, defaultValue: '[20]' }
                        }
                    },

                    // VERSION 0.5D: GRADIENT DESCENT
                    {
                        opcode: 'trainNetwork',
                        blockType: Scratch.BlockType.REPORTER,
                        text: 'train network inputs [INPUTS] layers [LAYERS] target [TARGET] learning rate [RATE]',
                        arguments: {
                            INPUTS: { type: Scratch.ArgumentType.STRING, defaultValue: '[2]' },
                            LAYERS: {
                                type: Scratch.ArgumentType.STRING,
                                defaultValue: '[{"weights":[[3]],"biases":[0],"activation":"none"},{"weights":[[2]],"biases":[0],"activation":"none"}]'
                            },
                            TARGET: { type: Scratch.ArgumentType.STRING, defaultValue: '[20]' },
                            RATE: { type: Scratch.ArgumentType.NUMBER, defaultValue: 0.01 }
                        }
                    }
                ],

                menus: {
                    ACTIVATION_MENU: {
                        acceptReporters: false,
                        items: ['none', 'ReLU', 'Sigmoid', 'Tanh']
                    }
                }
            };
        }

        // ================================================
        // BASIC NEURON
        // ================================================

        calculateNeuron(args) {
            return args.X1 * args.W1 + args.X2 * args.W2 + args.BIAS;
        }

        // ================================================
        // ACTIVATION FUNCTIONS
        // ================================================

        relu(args) {
            return Math.max(0, args.X);
        }

        sigmoid(args) {
            const x = args.X;

            if (x >= 0) {
                const exp = Math.exp(-x);
                return 1 / (1 + exp);
            } else {
                const exp = Math.exp(x);
                return exp / (1 + exp);
            }
        }

        tanh(args) {
            return Math.tanh(args.X);
        }

        // ================================================
        // JSON HELPERS
        // ================================================

        parseJSON(raw, name) {
            try {
                return JSON.parse(String(raw));
            } catch (error) {
                throw new Error(name + ' contains invalid JSON.');
            }
        }

        validateNumberArray(parsed, name) {
            if (
                !Array.isArray(parsed) ||
                parsed.length === 0 ||
                !parsed.every(value =>
                    typeof value === 'number' &&
                    Number.isFinite(value)
                )
            ) {
                throw new Error(name + ' must be a nonempty array of finite numbers.');
            }

            return parsed;
        }

        validateNumberMatrix(parsed, name) {
            if (
                !Array.isArray(parsed) ||
                parsed.length === 0 ||
                !parsed.every(row =>
                    Array.isArray(row) &&
                    row.length > 0 &&
                    row.every(value =>
                        typeof value === 'number' &&
                        Number.isFinite(value)
                    )
                )
            ) {
                throw new Error(name + ' must be a nonempty matrix of finite numbers.');
            }

            return parsed;
        }

        parseNumberArray(raw, name) {
            return this.validateNumberArray(this.parseJSON(raw, name), name);
        }

        parseNumberMatrix(raw, name) {
            return this.validateNumberMatrix(this.parseJSON(raw, name), name);
        }

        // ================================================
        // ACTIVATION SELECTION
        // ================================================

        applyActivation(value, activation) {
            switch (String(activation).toLowerCase()) {
                case 'none':
                    return value;

                case 'relu':
                    return Math.max(0, value);

                case 'sigmoid':
                    if (value >= 0) {
                        const exp = Math.exp(-value);
                        return 1 / (1 + exp);
                    } else {
                        const exp = Math.exp(value);
                        return exp / (1 + exp);
                    }

                case 'tanh':
                    return Math.tanh(value);

                default:
                    throw new Error('Unknown activation function: ' + activation);
            }
        }

        // ================================================
        // ACTIVATION DERIVATIVES
        // ================================================

        activationDerivative(z, a, activation) {
            switch (String(activation).toLowerCase()) {
                case 'none':
                    return 1;

                case 'relu':
                    return z > 0 ? 1 : 0;

                case 'sigmoid':
                    return a * (1 - a);

                case 'tanh':
                    return 1 - (a * a);

                default:
                    throw new Error('Unknown activation derivative: ' + activation);
            }
        }

        // ================================================
        // LAYER CALCULATION
        // ================================================

        calculateLayerValues(inputs, weights, biases, activation) {
            if (biases.length !== weights.length) {
                throw new Error('There must be one bias for every neuron.');
            }

            return weights.map((neuronWeights, neuronIndex) => {
                if (neuronWeights.length !== inputs.length) {
                    throw new Error('Neuron ' + (neuronIndex + 1) + ' has an incorrect number of weights.');
                }

                let sum = biases[neuronIndex];

                for (let i = 0; i < inputs.length; i++) {
                    sum += inputs[i] * neuronWeights[i];
                }

                if (!Number.isFinite(sum)) {
                    throw new Error('Neuron calculation produced a non-finite result.');
                }

                return this.applyActivation(sum, activation);
            });
        }

        calculateLayer(args) {
            try {
                const inputs = this.parseNumberArray(args.INPUTS, 'Inputs');
                const weights = this.parseNumberMatrix(args.WEIGHTS, 'Weights');
                const biases = this.parseNumberArray(args.BIASES, 'Biases');

                return JSON.stringify(
                    this.calculateLayerValues(inputs, weights, biases, args.ACTIVATION)
                );
            } catch (error) {
                return 'ERROR: ' + error.message;
            }
        }

        // ================================================
        // COMPLETE NETWORK
        // ================================================

        calculateNetwork(args) {
            try {
                let currentInputs = this.parseNumberArray(args.INPUTS, 'Inputs');
                const layers = this.parseJSON(args.LAYERS, 'Layers');

                if (!Array.isArray(layers) || layers.length === 0) {
                    throw new Error('The network must contain at least one layer.');
                }

                for (let i = 0; i < layers.length; i++) {
                    const layer = layers[i];

                    if (!layer || typeof layer !== 'object' || Array.isArray(layer)) {
                        throw new Error('Layer ' + (i + 1) + ' is invalid.');
                    }

                    const weights = this.validateNumberMatrix(layer.weights, 'Layer weights');
                    const biases = this.validateNumberArray(layer.biases, 'Layer biases');

                    if (typeof layer.activation !== 'string') {
                        throw new Error('Layer ' + (i + 1) + ' needs an activation function.');
                    }

                    currentInputs = this.calculateLayerValues(
                        currentInputs,
                        weights,
                        biases,
                        layer.activation
                    );
                }

                return JSON.stringify(currentInputs);
            } catch (error) {
                return 'ERROR: ' + error.message;
            }
        }

        // ================================================
        // LOSS FUNCTIONS
        // ================================================

        prepareLossVectors(targetRaw, predictionRaw) {
            const target = this.parseNumberArray(targetRaw, 'Target');
            const prediction = this.parseNumberArray(predictionRaw, 'Prediction');

            if (target.length !== prediction.length) {
                throw new Error('Target and prediction must contain the same number of values.');
            }

            return { target, prediction };
        }

        calculateMSE(args) {
            try {
                const vectors = this.prepareLossVectors(args.TARGET, args.PREDICTION);
                let total = 0;

                for (let i = 0; i < vectors.target.length; i++) {
                    const difference = vectors.target[i] - vectors.prediction[i];
                    total += difference * difference;
                }

                const result = total / vectors.target.length;

                if (!Number.isFinite(result)) {
                    throw new Error('MSE calculation produced a non-finite result.');
                }

                return result;
            } catch (error) {
                return 'ERROR: ' + error.message;
            }
        }

        calculateMAE(args) {
            try {
                const vectors = this.prepareLossVectors(args.TARGET, args.PREDICTION);
                let total = 0;

                for (let i = 0; i < vectors.target.length; i++) {
                    total += Math.abs(vectors.target[i] - vectors.prediction[i]);
                }

                const result = total / vectors.target.length;

                if (!Number.isFinite(result)) {
                    throw new Error('MAE calculation produced a non-finite result.');
                }

                return result;
            } catch (error) {
                return 'ERROR: ' + error.message;
            }
        }

        // ================================================
        // LOSS DERIVATIVES
        // ================================================

        calculateMSEDerivative(args) {
            try {
                const vectors = this.prepareLossVectors(args.TARGET, args.PREDICTION);
                const count = vectors.target.length;

                const derivatives = vectors.target.map((target, i) =>
                    2 * (vectors.prediction[i] - target) / count
                );

                if (!derivatives.every(Number.isFinite)) {
                    throw new Error('MSE derivative produced a non-finite result.');
                }

                return JSON.stringify(derivatives);
            } catch (error) {
                return 'ERROR: ' + error.message;
            }
        }

        calculateMAEDerivative(args) {
            try {
                const vectors = this.prepareLossVectors(args.TARGET, args.PREDICTION);
                const count = vectors.target.length;

                const derivatives = vectors.target.map((target, i) => {
                    if (vectors.prediction[i] > target) return 1 / count;
                    if (vectors.prediction[i] < target) return -1 / count;
                    return 0;
                });

                return JSON.stringify(derivatives);
            } catch (error) {
                return 'ERROR: ' + error.message;
            }
        }

        // ================================================
        // BACKPROPAGATION - VERSION 0.5C
        // ================================================

        calculateBackpropagation(args) {
            try {
                const startingInputs = this.parseNumberArray(args.INPUTS, 'Inputs');
                const target = this.parseNumberArray(args.TARGET, 'Target');
                const layers = this.parseJSON(args.LAYERS, 'Layers');

                if (!Array.isArray(layers) || layers.length === 0) {
                    throw new Error('The network must contain at least one layer.');
                }

                const cache = [];
                let currentInputs = startingInputs;

                // FORWARD PASS
                for (let layerIndex = 0; layerIndex < layers.length; layerIndex++) {
                    const layer = layers[layerIndex];

                    if (!layer || typeof layer !== 'object' || Array.isArray(layer)) {
                        throw new Error('Layer ' + (layerIndex + 1) + ' is invalid.');
                    }

                    const weights = this.validateNumberMatrix(layer.weights, 'Layer weights');
                    const biases = this.validateNumberArray(layer.biases, 'Layer biases');

                    if (biases.length !== weights.length) {
                        throw new Error('There must be one bias for every neuron.');
                    }

                    if (typeof layer.activation !== 'string') {
                        throw new Error('Layer needs an activation function.');
                    }

                    const layerInputs = currentInputs.slice();
                    const zValues = [];
                    const activations = [];

                    for (let neuron = 0; neuron < weights.length; neuron++) {
                        if (weights[neuron].length !== layerInputs.length) {
                            throw new Error('Incorrect number of weights in layer ' + (layerIndex + 1) + '.');
                        }

                        let z = biases[neuron];

                        for (let j = 0; j < layerInputs.length; j++) {
                            z += layerInputs[j] * weights[neuron][j];
                        }

                        if (!Number.isFinite(z)) {
                            throw new Error('Forward pass produced a non-finite value.');
                        }

                        const activation = this.applyActivation(z, layer.activation);

                        if (!Number.isFinite(activation)) {
                            throw new Error('Activation produced a non-finite value.');
                        }

                        zValues.push(z);
                        activations.push(activation);
                    }

                    cache.push({
                        inputs: layerInputs,
                        weights: weights,
                        zValues: zValues,
                        activations: activations,
                        activation: layer.activation
                    });

                    currentInputs = activations;
                }

                // CHECK OUTPUT
                const predictions = currentInputs;

                if (predictions.length !== target.length) {
                    throw new Error('Network output and target must have the same number of values.');
                }

                // CALCULATE MSE
                let totalSquaredError = 0;

                for (let i = 0; i < target.length; i++) {
                    const difference = predictions[i] - target[i];
                    totalSquaredError += difference * difference;
                }

                const loss = totalSquaredError / target.length;

                if (!Number.isFinite(loss)) {
                    throw new Error('Loss calculation produced a non-finite result.');
                }

                // DERIVATIVE OF MSE
                let gradients = predictions.map((prediction, i) =>
                    2 * (prediction - target[i]) / predictions.length
                );

                const weightGradients = new Array(cache.length);
                const biasGradients = new Array(cache.length);

                // BACKWARD PASS
                for (let layerIndex = cache.length - 1; layerIndex >= 0; layerIndex--) {
                    const layer = cache[layerIndex];

                    const layerWeightGradients = [];
                    const layerBiasGradients = [];

                    const previousGradients = new Array(layer.inputs.length).fill(0);

                    for (let neuron = 0; neuron < layer.weights.length; neuron++) {
                        const derivative = this.activationDerivative(
                            layer.zValues[neuron],
                            layer.activations[neuron],
                            layer.activation
                        );

                        const delta = gradients[neuron] * derivative;

                        if (!Number.isFinite(delta)) {
                            throw new Error('Backpropagation produced a non-finite error signal.');
                        }

                        const neuronWeightGradients = [];

                        for (let inputIndex = 0; inputIndex < layer.inputs.length; inputIndex++) {
                            const weightGradient = delta * layer.inputs[inputIndex];

                            if (!Number.isFinite(weightGradient)) {
                                throw new Error('Weight gradient is non-finite.');
                            }

                            neuronWeightGradients.push(weightGradient);

                            previousGradients[inputIndex] +=
                                delta * layer.weights[neuron][inputIndex];
                        }

                        layerWeightGradients.push(neuronWeightGradients);
                        layerBiasGradients.push(delta);
                    }

                    weightGradients[layerIndex] = layerWeightGradients;
                    biasGradients[layerIndex] = layerBiasGradients;

                    if (layerIndex > 0) {
                        const previousLayer = cache[layerIndex - 1];
                        const nextGradients = [];

                        for (let neuron = 0; neuron < previousLayer.activations.length; neuron++) {
                            const derivative = this.activationDerivative(
                                previousLayer.zValues[neuron],
                                previousLayer.activations[neuron],
                                previousLayer.activation
                            );

                            nextGradients.push(previousGradients[neuron] * derivative);
                        }

                        gradients = nextGradients;
                    }
                }

                return JSON.stringify({
                    predictions: predictions,
                    loss: loss,
                    weightGradients: weightGradients,
                    biasGradients: biasGradients
                });

            } catch (error) {
                return 'ERROR: ' + error.message;
            }
        }

        // ================================================
        // GRADIENT DESCENT - VERSION 0.5D
        // ================================================

        trainNetwork(args) {
            try {
                // Read the learning rate.
                const learningRate = Number(args.RATE);

                if (!Number.isFinite(learningRate) || learningRate < 0) {
                    throw new Error('Learning rate must be a finite, nonnegative number.');
                }

                // Calculate gradients using our existing
                // backpropagation function.
                const backpropResult = this.calculateBackpropagation({
                    INPUTS: args.INPUTS,
                    LAYERS: args.LAYERS,
                    TARGET: args.TARGET
                });

                // Backpropagation returns an error as text
                // if something is wrong.
                if (typeof backpropResult !== 'string' ||
                    backpropResult.startsWith('ERROR:')) {
                    return backpropResult;
                }

                const results = JSON.parse(backpropResult);

                // Read the original network.
                const originalLayers = this.parseJSON(args.LAYERS, 'Layers');

                // Make a separate copy.
                // This prevents us from changing the
                // original JSON data.
                const updatedLayers = JSON.parse(
                    JSON.stringify(originalLayers)
                );

                // Get the gradients.
                const weightGradients = results.weightGradients;
                const biasGradients = results.biasGradients;

                // Check that all layer counts match.
                if (
                    updatedLayers.length !== weightGradients.length ||
                    updatedLayers.length !== biasGradients.length
                ) {
                    throw new Error('Gradient and layer counts do not match.');
                }

                // UPDATE EVERY LAYER
                for (let layerIndex = 0; layerIndex < updatedLayers.length; layerIndex++) {
                    const layer = updatedLayers[layerIndex];

                    if (
                        !Array.isArray(layer.weights) ||
                        !Array.isArray(layer.biases) ||
                        layer.weights.length !== weightGradients[layerIndex].length ||
                        layer.biases.length !== biasGradients[layerIndex].length
                    ) {
                        throw new Error('Gradient dimensions do not match layer ' + (layerIndex + 1) + '.');
                    }

                    // UPDATE EVERY WEIGHT
                    for (let neuron = 0; neuron < layer.weights.length; neuron++) {
                        if (
                            layer.weights[neuron].length !==
                            weightGradients[layerIndex][neuron].length
                        ) {
                            throw new Error('Weight gradient dimensions are incorrect.');
                        }

                        for (let inputIndex = 0;
                            inputIndex < layer.weights[neuron].length;
                            inputIndex++
                        ) {
                            // Gradient descent formula:
                            //
                            // new weight =
                            // old weight - learning rate * gradient

                            const oldWeight = layer.weights[neuron][inputIndex];
                            const gradient = weightGradients[layerIndex][neuron][inputIndex];

                            const newWeight =
                                oldWeight - learningRate * gradient;

                            if (!Number.isFinite(newWeight)) {
                                throw new Error('Updated weight is non-finite.');
                            }

                            layer.weights[neuron][inputIndex] = newWeight;
                        }
                    }

                    // UPDATE EVERY BIAS
                    for (let neuron = 0; neuron < layer.biases.length; neuron++) {
                        // Biases use the exact same formula.
                        const newBias =
                            layer.biases[neuron] -
                            learningRate * biasGradients[layerIndex][neuron];

                        if (!Number.isFinite(newBias)) {
                            throw new Error('Updated bias is non-finite.');
                        }

                        layer.biases[neuron] = newBias;
                    }
                }

                // Return the new network and information
                // about the training step.
                return JSON.stringify({
                    updatedLayers: updatedLayers,
                    predictions: results.predictions,
                    loss: results.loss,
                    weightGradients: weightGradients,
                    biasGradients: biasGradients,
                    learningRate: learningRate
                });

            } catch (error) {
                return 'ERROR: ' + error.message;
            }
        }
    }

    // Register our extension.
    Scratch.extensions.register(new MyAI());

})(Scratch);
