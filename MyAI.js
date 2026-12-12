
(function (Scratch) {
    'use strict';

    // ==================================================
    // MY AI - MASTER EXTENSION
    // Version 0.5C
    //
    //hi
    // FEATURES:
    // 1. Neuron calculations
    // 2. ReLU, Sigmoid, Tanh
    // 3. Individual layer calculations
    // 4. Connected neural networks
    // 5. MSE and MAE loss
    // 6. MSE and MAE derivatives
    // 7. Multi-layer backpropagation (NEW)
    //
    // Backpropagation calculates gradients.
    // It does NOT update weights yet.
    // ==================================================

    class MyAI {

        getInfo() {
            return {
                id: 'myai',
                name: 'My AI',

                blocks: [

                    // INDIVIDUAL NEURON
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

                    // ACTIVATION FUNCTIONS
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

                    // INDIVIDUAL LAYER
                    {
                        opcode: 'calculateLayer',
                        blockType: Scratch.BlockType.REPORTER,
                        text: 'calculate layer inputs [INPUTS] weights [WEIGHTS] biases [BIASES] activation [ACTIVATION]',
                        arguments: {
                            INPUTS: {
                                type: Scratch.ArgumentType.STRING,
                                defaultValue: '[2,3]'
                            },
                            WEIGHTS: {
                                type: Scratch.ArgumentType.STRING,
                                defaultValue: '[[0.5,0.2],[0.1,0.4],[-0.3,0.8]]'
                            },
                            BIASES: {
                                type: Scratch.ArgumentType.STRING,
                                defaultValue: '[0.1,0,0.2]'
                            },
                            ACTIVATION: {
                                type: Scratch.ArgumentType.STRING,
                                menu: 'ACTIVATION_MENU'
                            }
                        }
                    },

                    // CONNECTED NETWORK
                    {
                        opcode: 'calculateNetwork',
                        blockType: Scratch.BlockType.REPORTER,
                        text: 'calculate network inputs [INPUTS] layers [LAYERS]',
                        arguments: {
                            INPUTS: {
                                type: Scratch.ArgumentType.STRING,
                                defaultValue: '[2,3]'
                            },
                            LAYERS: {
                                type: Scratch.ArgumentType.STRING,
                                defaultValue:
                                    '[{"weights":[[0.5,0.2],[0.1,0.4],[-0.3,0.8]],"biases":[0.1,0,0.2],"activation":"ReLU"},{"weights":[[0.2,0.4,-0.5],[-0.3,0.1,0.6]],"biases":[0.05,-0.2],"activation":"none"}]'
                            }
                        }
                    },

                    // MSE
                    {
                        opcode: 'calculateMSE',
                        blockType: Scratch.BlockType.REPORTER,
                        text: 'calculate MSE target [TARGET] prediction [PREDICTION]',
                        arguments: {
                            TARGET: {
                                type: Scratch.ArgumentType.STRING,
                                defaultValue: '[0,1]'
                            },
                            PREDICTION: {
                                type: Scratch.ArgumentType.STRING,
                                defaultValue: '[-0.05,0.63]'
                            }
                        }
                    },

                    // MAE
                    {
                        opcode: 'calculateMAE',
                        blockType: Scratch.BlockType.REPORTER,
                        text: 'calculate MAE target [TARGET] prediction [PREDICTION]',
                        arguments: {
                            TARGET: {
                                type: Scratch.ArgumentType.STRING,
                                defaultValue: '[0,1]'
                            },
                            PREDICTION: {
                                type: Scratch.ArgumentType.STRING,
                                defaultValue: '[-0.05,0.63]'
                            }
                        }
                    },

                    // MSE DERIVATIVE
                    {
                        opcode: 'calculateMSEDerivative',
                        blockType: Scratch.BlockType.REPORTER,
                        text: 'calculate MSE derivative target [TARGET] prediction [PREDICTION]',
                        arguments: {
                            TARGET: {
                                type: Scratch.ArgumentType.STRING,
                                defaultValue: '[10,20]'
                            },
                            PREDICTION: {
                                type: Scratch.ArgumentType.STRING,
                                defaultValue: '[6,25]'
                            }
                        }
                    },

                    // MAE DERIVATIVE
                    {
                        opcode: 'calculateMAEDerivative',
                        blockType: Scratch.BlockType.REPORTER,
                        text: 'calculate MAE derivative target [TARGET] prediction [PREDICTION]',
                        arguments: {
                            TARGET: {
                                type: Scratch.ArgumentType.STRING,
                                defaultValue: '[10,20]'
                            },
                            PREDICTION: {
                                type: Scratch.ArgumentType.STRING,
                                defaultValue: '[6,25]'
                            }
                        }
                    },

                    // VERSION 0.5C: BACKPROPAGATION
                    {
                        opcode: 'calculateBackpropagation',
                        blockType: Scratch.BlockType.REPORTER,
                        text: 'calculate backpropagation inputs [INPUTS] layers [LAYERS] target [TARGET]',
                        arguments: {
                            INPUTS: {
                                type: Scratch.ArgumentType.STRING,
                                defaultValue: '[2]'
                            },
                            LAYERS: {
                                type: Scratch.ArgumentType.STRING,
                                defaultValue:
                                    '[{"weights":[[3]],"biases":[0],"activation":"none"},{"weights":[[2]],"biases":[0],"activation":"none"}]'
                            },
                            TARGET: {
                                type: Scratch.ArgumentType.STRING,
                                defaultValue: '[20]'
                            }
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
        // SECTION 2 - INDIVIDUAL NEURON
        // ================================================

        calculateNeuron(args) {
            return (
                args.X1 * args.W1 +
                args.X2 * args.W2 +
                args.BIAS
            );
        }


        // ================================================
        // SECTION 3 - ACTIVATION FUNCTIONS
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
        // SECTION 4 - JSON AND VALIDATION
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
                throw new Error(
                    name + ' must be a nonempty array of finite numbers.'
                );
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
                throw new Error(
                    name + ' must be a nonempty matrix of finite numbers.'
                );
            }

            return parsed;
        }

        parseNumberArray(raw, name) {
            return this.validateNumberArray(
                this.parseJSON(raw, name),
                name
            );
        }

        parseNumberMatrix(raw, name) {
            return this.validateNumberMatrix(
                this.parseJSON(raw, name),
                name
            );
        }


        // ================================================
        // SECTION 5 - ACTIVATION SELECTION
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
                    throw new Error(
                        'Unknown activation function: ' + activation
                    );
            }
        }


        // ================================================
        // SECTION 6 - ACTIVATION DERIVATIVES
        // ================================================

        // Calculates the derivative of an activation.
        //
        // z = value before activation
        // a = value after activation
        //
        // We need both values for some derivatives.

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
                    throw new Error(
                        'Unknown activation derivative: ' + activation
                    );
            }
        }


        // ================================================
        // SECTION 7 - CORE LAYER CALCULATION
        // ================================================

        calculateLayerValues(inputs, weights, biases, activation) {

            if (biases.length !== weights.length) {
                throw new Error(
                    'There must be one bias for every neuron.'
                );
            }

            const outputs = weights.map(
                (neuronWeights, neuronIndex) => {

                    if (neuronWeights.length !== inputs.length) {
                        throw new Error(
                            'Neuron ' + (neuronIndex + 1) +
                            ' has an incorrect number of weights.'
                        );
                    }

                    let sum = biases[neuronIndex];

                    for (let i = 0; i < inputs.length; i++) {
                        sum += inputs[i] * neuronWeights[i];
                    }

                    if (!Number.isFinite(sum)) {
                        throw new Error(
                            'Neuron calculation produced a non-finite result.'
                        );
                    }

                    return this.applyActivation(sum, activation);
                }
            );

            return outputs;
        }


        // ================================================
        // SECTION 8 - INDIVIDUAL LAYER
        // ================================================

        calculateLayer(args) {
            try {
                const inputs = this.parseNumberArray(
                    args.INPUTS,
                    'Inputs'
                );

                const weights = this.parseNumberMatrix(
                    args.WEIGHTS,
                    'Weights'
                );

                const biases = this.parseNumberArray(
                    args.BIASES,
                    'Biases'
                );

                const outputs = this.calculateLayerValues(
                    inputs,
                    weights,
                    biases,
                    args.ACTIVATION
                );

                return JSON.stringify(outputs);

            } catch (error) {
                return 'ERROR: ' + error.message;
            }
        }


        // ================================================
        // SECTION 9 - COMPLETE NETWORK
        // ================================================

        // Forward propagation through every layer.

        calculateNetwork(args) {
            try {
                const startingInputs = this.parseNumberArray(
                    args.INPUTS,
                    'Inputs'
                );

                const layers = this.parseJSON(
                    args.LAYERS,
                    'Layers'
                );

                if (!Array.isArray(layers) || layers.length === 0) {
                    throw new Error(
                        'The network must contain at least one layer.'
                    );
                }

                let currentInputs = startingInputs;

                for (let i = 0; i < layers.length; i++) {
                    const layer = layers[i];

                    if (
                        layer === null ||
                        typeof layer !== 'object' ||
                        Array.isArray(layer)
                    ) {
                        throw new Error(
                            'Layer ' + (i + 1) + ' is invalid.'
                        );
                    }

                    const weights = this.validateNumberMatrix(
                        layer.weights,
                        'Layer ' + (i + 1) + ' weights'
                    );

                    const biases = this.validateNumberArray(
                        layer.biases,
                        'Layer ' + (i + 1) + ' biases'
                    );

                    if (typeof layer.activation !== 'string') {
                        throw new Error(
                            'Layer ' + (i + 1) +
                            ' needs an activation function.'
                        );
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
        // SECTION 10 - LOSS FUNCTIONS
        // ================================================

        prepareLossVectors(targetRaw, predictionRaw) {
            const target = this.parseNumberArray(
                targetRaw,
                'Target'
            );

            const prediction = this.parseNumberArray(
                predictionRaw,
                'Prediction'
            );

            if (target.length !== prediction.length) {
                throw new Error(
                    'Target and prediction must contain the same number of values.'
                );
            }

            return { target, prediction };
        }

        calculateMSE(args) {
            try {
                const vectors = this.prepareLossVectors(
                    args.TARGET,
                    args.PREDICTION
                );

                let totalSquaredError = 0;

                for (let i = 0; i < vectors.target.length; i++) {
                    const difference =
                        vectors.target[i] - vectors.prediction[i];

                    totalSquaredError += difference * difference;
                }

                const mse =
                    totalSquaredError / vectors.target.length;

                if (!Number.isFinite(mse)) {
                    throw new Error(
                        'MSE calculation produced a non-finite result.'
                    );
                }

                return mse;

            } catch (error) {
                return 'ERROR: ' + error.message;
            }
        }

        calculateMAE(args) {
            try {
                const vectors = this.prepareLossVectors(
                    args.TARGET,
                    args.PREDICTION
                );

                let totalAbsoluteError = 0;

                for (let i = 0; i < vectors.target.length; i++) {
                    totalAbsoluteError += Math.abs(
                        vectors.target[i] - vectors.prediction[i]
                    );
                }

                const mae =
                    totalAbsoluteError / vectors.target.length;

                if (!Number.isFinite(mae)) {
                    throw new Error(
                        'MAE calculation produced a non-finite result.'
                    );
                }

                return mae;

            } catch (error) {
                return 'ERROR: ' + error.message;
            }
        }


        // ================================================
        // SECTION 11 - LOSS DERIVATIVES
        // ================================================

        calculateMSEDerivative(args) {
            try {
                const vectors = this.prepareLossVectors(
                    args.TARGET,
                    args.PREDICTION
                );

                const count = vectors.target.length;
                const derivatives = [];

                for (let i = 0; i < count; i++) {
                    const derivative =
                        2 *
                        (vectors.prediction[i] - vectors.target[i]) /
                        count;

                    if (!Number.isFinite(derivative)) {
                        throw new Error(
                            'MSE derivative produced a non-finite result.'
                        );
                    }

                    derivatives.push(derivative);
                }

                return JSON.stringify(derivatives);

            } catch (error) {
                return 'ERROR: ' + error.message;
            }
        }

        calculateMAEDerivative(args) {
            try {
                const vectors = this.prepareLossVectors(
                    args.TARGET,
                    args.PREDICTION
                );

                const count = vectors.target.length;
                const derivatives = [];

                for (let i = 0; i < count; i++) {
                    let derivative = 0;

                    if (
                        vectors.prediction[i] >
                        vectors.target[i]
                    ) {
                        derivative = 1 / count;

                    } else if (
                        vectors.prediction[i] <
                        vectors.target[i]
                    ) {
                        derivative = -1 / count;
                    }

                    derivatives.push(derivative);
                }

                return JSON.stringify(derivatives);

            } catch (error) {
                return 'ERROR: ' + error.message;
            }
        }


        // ================================================
        // SECTION 12 - BACKPROPAGATION (VERSION 0.5C)
        // ================================================

        // This function performs two major operations:
        //
        // 1. Forward pass:
        //    Calculate and save every layer's values.
        //
        // 2. Backward pass:
        //    Calculate gradients from the output layer
        //    back toward the first layer.
        //
        // It returns gradients for every weight and bias.
        // It does NOT modify the network's parameters.

        calculateBackpropagation(args) {
            try {

                // ----------------------------------------
                // STEP 1: READ THE INPUTS
                // ----------------------------------------

                const startingInputs = this.parseNumberArray(
                    args.INPUTS,
                    'Inputs'
                );

                const target = this.parseNumberArray(
                    args.TARGET,
                    'Target'
                );

                const layers = this.parseJSON(
                    args.LAYERS,
                    'Layers'
                );

                if (!Array.isArray(layers) || layers.length === 0) {
                    throw new Error(
                        'The network must contain at least one layer.'
                    );
                }


                // ----------------------------------------
                // STEP 2: FORWARD PASS
                // ----------------------------------------

                // Cache stores information we need later.
                const cache = [];

                // The first layer receives the original input.
                let currentInputs = startingInputs;

                for (let layerIndex = 0;
                    layerIndex < layers.length;
                    layerIndex++
                ) {

                    const layer = layers[layerIndex];

                    if (
                        layer === null ||
                        typeof layer !== 'object' ||
                        Array.isArray(layer)
                    ) {
                        throw new Error(
                            'Layer ' + (layerIndex + 1) + ' is invalid.'
                        );
                    }

                    const weights = this.validateNumberMatrix(
                        layer.weights,
                        'Layer ' + (layerIndex + 1) + ' weights'
                    );

                    const biases = this.validateNumberArray(
                        layer.biases,
                        'Layer ' + (layerIndex + 1) + ' biases'
                    );

                    if (typeof layer.activation !== 'string') {
                        throw new Error(
                            'Layer ' + (layerIndex + 1) +
                            ' needs an activation function.'
                        );
                    }

                    if (biases.length !== weights.length) {
                        throw new Error(
                            'Layer ' + (layerIndex + 1) +
                            ' must have one bias per neuron.'
                        );
                    }

                    // Save the inputs entering this layer.
                    const layerInputs = currentInputs.slice();

                    // Store each neuron's pre-activation value.
                    const zValues = [];

                    // Store each neuron's activation output.
                    const activations = [];

                    for (let neuron = 0;
                        neuron < weights.length;
                        neuron++
                    ) {

                        if (
                            weights[neuron].length !==
                            layerInputs.length
                        ) {
                            throw new Error(
                                'Layer ' + (layerIndex + 1) +
                                ' has an incorrect number of weights.'
                            );
                        }

                        let z = biases[neuron];

                        for (let inputIndex = 0;
                            inputIndex < layerInputs.length;
                            inputIndex++
                        ) {
                            z +=
                                layerInputs[inputIndex] *
                                weights[neuron][inputIndex];
                        }

                        if (!Number.isFinite(z)) {
                            throw new Error(
                                'Forward pass produced a non-finite value.'
                            );
                        }

                        const activation = this.applyActivation(
                            z,
                            layer.activation
                        );

                        if (!Number.isFinite(activation)) {
                            throw new Error(
                                'Activation produced a non-finite value.'
                            );
                        }

                        zValues.push(z);
                        activations.push(activation);
                    }

                    // Save everything needed for backpropagation.
                    cache.push({
                        inputs: layerInputs,
                        weights: weights,
                        biases: biases,
                        zValues: zValues,
                        activations: activations,
                        activation: layer.activation
                    });

                    // Connect this layer to the next one.
                    currentInputs = activations;
                }


                // ----------------------------------------
                // STEP 3: CHECK THE NETWORK OUTPUT
                // ----------------------------------------

                const predictions = currentInputs;

                if (predictions.length !== target.length) {
                    throw new Error(
                        'The network output and target must have the same number of values.'
                    );
                }


                // ----------------------------------------
                // STEP 4: CALCULATE THE LOSS
                // ----------------------------------------

                let totalSquaredError = 0;

                for (let i = 0; i < target.length; i++) {
                    const difference =
                        predictions[i] - target[i];

                    totalSquaredError +=
                        difference * difference;
                }

                const loss = totalSquaredError / target.length;

                if (!Number.isFinite(loss)) {
                    throw new Error(
                        'Loss calculation produced a non-finite result.'
                    );
                }


                // ----------------------------------------
                // STEP 5: DERIVATIVE OF THE LOSS
                // ----------------------------------------

                // dMSE/dPrediction =
                // 2 * (prediction - target) / number of outputs.

                let gradients = [];

                for (let i = 0; i < predictions.length; i++) {
                    gradients.push(
                        2 *
                        (predictions[i] - target[i]) /
                        predictions.length
                    );
                }


                // ----------------------------------------
                // STEP 6: PREPARE GRADIENT STORAGE
                // ----------------------------------------

                // Each layer gets its own weight gradients.
                const weightGradients =
                    new Array(cache.length);

                // Each layer gets its own bias gradients.
                const biasGradients =
                    new Array(cache.length);


                // ----------------------------------------
                // STEP 7: BACKWARD PASS
                // ----------------------------------------

                // Start at the final layer.
                //
                // Move backward until we reach the first layer.

                for (let layerIndex = cache.length - 1;
                    layerIndex >= 0;
                    layerIndex--
                ) {

                    const layer = cache[layerIndex];

                    const layerWeightGradients = [];
                    const layerBiasGradients = [];

                    // These gradients will be passed to
                    // the previous layer.
                    const previousGradients =
                        new Array(layer.inputs.length).fill(0);


                    // ------------------------------------
                    // PROCESS EVERY NEURON
                    // ------------------------------------

                    for (let neuron = 0;
                        neuron < layer.weights.length;
                        neuron++
                    ) {

                        // Calculate activation derivative.
                        const activationDerivative =
                            this.activationDerivative(
                                layer.zValues[neuron],
                                layer.activations[neuron],
                                layer.activation
                            );

                        // Error signal:
                        //
                        // delta =
                        // gradient of loss with respect
                        // to activation
                        // multiplied by activation derivative.

                        const delta =
                            gradients[neuron] *
                            activationDerivative;

                        if (!Number.isFinite(delta)) {
                            throw new Error(
                                'Backpropagation produced a non-finite error signal.'
                            );
                        }


                        // --------------------------------
                        // CALCULATE WEIGHT GRADIENTS
                        // --------------------------------

                        const neuronWeightGradients = [];

                        for (let inputIndex = 0;
                            inputIndex < layer.inputs.length;
                            inputIndex++
                        ) {

                            // Weight gradient:
                            //
                            // dLoss/dWeight = delta * input

                            const weightGradient =
                                delta * layer.inputs[inputIndex];

                            if (!Number.isFinite(weightGradient)) {
                                throw new Error(
                                    'Weight gradient is non-finite.'
                                );
                            }

                            neuronWeightGradients.push(
                                weightGradient
                            );


                            // --------------------------------
                            // PASS GRADIENT TO PREVIOUS LAYER
                            // --------------------------------

                            // Each previous neuron receives
                            // a contribution from this neuron.
                            //
                            // dLoss/dPreviousActivation =
                            // delta * connecting weight

                            previousGradients[inputIndex] +=
                                delta *
                                layer.weights[neuron][inputIndex];
                        }

                        layerWeightGradients.push(
                            neuronWeightGradients
                        );


                        // --------------------------------
                        // CALCULATE BIAS GRADIENT
                        // --------------------------------

                        // Bias gradient is simply delta.

                        layerBiasGradients.push(delta);
                    }


                    // Save this layer's gradients
                    // in their original layer position.

                    weightGradients[layerIndex] =
                        layerWeightGradients;

                    biasGradients[layerIndex] =
                        layerBiasGradients;


                    // ------------------------------------
                    // PREPARE FOR THE PREVIOUS LAYER
                    // ------------------------------------

                    if (layerIndex > 0) {

                        const previousLayer =
                            cache[layerIndex - 1];

                        const nextGradients = [];

                        for (let neuron = 0;
                            neuron < previousLayer.activations.length;
                            neuron++
                        ) {

                            // Apply the previous layer's
                            // activation derivative.

                            const derivative =
                                this.activationDerivative(
                                    previousLayer.zValues[neuron],
                                    previousLayer.activations[neuron],
                                    previousLayer.activation
                                );

                            nextGradients.push(
                                previousGradients[neuron] *
                                derivative
                            );
                        }

                        // These become the gradients for
                        // the previous layer's activations.
                        gradients = nextGradients;
                    }
                }


                // ----------------------------------------
                // STEP 8: RETURN THE RESULTS
                // ----------------------------------------

                // We return a JSON object containing:
                //
                // predictions:
                // The network's final output.
                //
                // loss:
                // Its MSE.
                //
                // weightGradients:
                // A matrix of gradients for each layer.
                //
                // biasGradients:
                // A vector of gradients for each layer.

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

    }


    // ================================================
    // REGISTER EXTENSION
    // ================================================

    Scratch.extensions.register(new MyAI());

})(Scratch);
