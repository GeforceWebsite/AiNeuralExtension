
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
                    // ------------------------------------------
                    // ORIGINAL NEURAL NETWORK BLOCKS
                    // ------------------------------------------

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
                    },

                    // ------------------------------------------
                    // NEW TEXT PROCESSING BLOCKS
                    // ------------------------------------------

                    {
                        opcode: "tokenizeText",
                        blockType: Scratch.BlockType.REPORTER,
                        text: "tokenize text [TEXT]",
                        arguments: {
                            TEXT: {
                                type: Scratch.ArgumentType.STRING,
                                defaultValue: "Hello, how are you?"
                            }
                        }
                    },
                    {
                        opcode: "createVocabulary",
                        blockType: Scratch.BlockType.REPORTER,
                        text: "create vocabulary from text [TEXT]",
                        arguments: {
                            TEXT: {
                                type: Scratch.ArgumentType.STRING,
                                defaultValue: "Hello, how are you?"
                            }
                        }
                    },
                    {
                        opcode: "addToVocabulary",
                        blockType: Scratch.BlockType.REPORTER,
                        text: "add text [TEXT] to vocabulary [VOCAB]",
                        arguments: {
                            TEXT: {
                                type: Scratch.ArgumentType.STRING,
                                defaultValue: "I am learning."
                            },
                            VOCAB: {
                                type: Scratch.ArgumentType.STRING,
                                defaultValue: '{"tokens":["<PAD>","<UNK>","<BOS>","<EOS>"]}'
                            }
                        }
                    },
                    {
                        opcode: "encodeText",
                        blockType: Scratch.BlockType.REPORTER,
                        text: "encode text [TEXT] with vocabulary [VOCAB]",
                        arguments: {
                            TEXT: {
                                type: Scratch.ArgumentType.STRING,
                                defaultValue: "Hello, how are you?"
                            },
                            VOCAB: {
                                type: Scratch.ArgumentType.STRING,
                                defaultValue: '{"tokens":["<PAD>","<UNK>","<BOS>","<EOS>","hello",",","how","are","you","?"]}'
                            }
                        }
                    },
                    {
                        opcode: "decodeTokens",
                        blockType: Scratch.BlockType.REPORTER,
                        text: "decode tokens [TOKENS] with vocabulary [VOCAB]",
                        arguments: {
                            TOKENS: {
                                type: Scratch.ArgumentType.STRING,
                                defaultValue: "[2,4,5,6,7,8,9,3]"
                            },
                            VOCAB: {
                                type: Scratch.ArgumentType.STRING,
                                defaultValue: '{"tokens":["<PAD>","<UNK>","<BOS>","<EOS>","hello",",","how","are","you","?"]}'
                            }
                        }
                    },
                    {
                        opcode: "vocabularySize",
                        blockType: Scratch.BlockType.REPORTER,
                        text: "vocabulary size [VOCAB]",
                        arguments: {
                            VOCAB: {
                                type: Scratch.ArgumentType.STRING,
                                defaultValue: '{"tokens":["<PAD>","<UNK>","<BOS>","<EOS>"]}'
                            }
                        }
                    }
                ]
            };
        }

        // ==================================================
        // GENERAL HELPERS
        // ==================================================

        // Parses JSON text and gives a readable error if invalid.
        parseJSON(value, name) {
            try {
                return JSON.parse(value);
            } catch (error) {
                throw new Error(name + " must contain valid JSON.");
            }
        }

        // Checks that an array contains finite numbers.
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

        // Makes a copy of the network so the original is not changed.
        copyLayers(layers) {
            return JSON.parse(JSON.stringify(layers));
        }

        // Returns JSON text to a Scratch reporter block.
        // Errors are also returned as JSON so they can be inspected in Scratch.
        report(callback) {
            try {
                return JSON.stringify(callback());
            } catch (error) {
                return JSON.stringify({
                    error: error.message || "An unknown error occurred."
                });
            }
        }

        // ==================================================
        // ACTIVATION FUNCTIONS
        // ==================================================

        activate(value, activation) {
            switch (activation || "none") {
                case "relu":
                    return Math.max(0, value);

                case "sigmoid":
                    // This version avoids overflow for very negative values.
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

        // ==================================================
        // NETWORK VALIDATION
        // ==================================================

        // Checks the layout and values of every neural-network layer.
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

                // The next layer receives one input from each neuron here.
                expectedInputs = layer.weights.length;
            }

            return true;
        }

        // ==================================================
        // FORWARD PROPAGATION
        // ==================================================

        // Calculates the output of one layer.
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

        // Runs the inputs through every layer.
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

        // Runs forward propagation while saving intermediate values.
        // Backpropagation needs these values to calculate gradients.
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

        // ==================================================
        // LOSS FUNCTIONS
        // ==================================================

        // Mean squared error.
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

        // Mean absolute error.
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

        // Derivative of mean squared error.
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

        // Derivative of mean absolute error.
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

        // ==================================================
        // BACKPROPAGATION
        // ==================================================

        // Calculates how much every weight and bias contributed to the error.
        backpropagation(inputs, layers, target) {
            this.numberArray(target, "Target");

            const cache = this.forwardWithCache(inputs, layers);
            const predictions = cache.predictions;

            if (target.length !== predictions.length) {
                throw new Error("Target size must match network output size.");
            }

            const layerCount = layers.length;
            const deltas = new Array(layerCount);

            // Start by calculating the output layer's error.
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

            // Calculate each weight gradient and bias gradient.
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

        // ==================================================
        // TRAINING
        // ==================================================

        // Trains on one example using gradient descent.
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

        // Measures the average loss across a dataset without training.
        evaluateDataset(layers, examples) {
            let totalLoss = 0;

            for (const example of examples) {
                const prediction = this.forward(example.inputs, layers);
                totalLoss += this.mse(example.target, prediction);
            }

            return totalLoss / examples.length;
        }

        // Checks all training examples before training begins.
        validateDataset(layers, examples) {
            if (!Array.isArray(examples) || examples.length === 0) {
                throw new Error("Examples must be a non-empty array.");
            }

            for (let i = 0; i < examples.length; i++) {
                const example = examples[i];

                if (!example || typeof example !== "object") {
                    throw new Error("Example " + i + " is invalid.");
                }

                this.numberArray(example.inputs, "Example " + i + " inputs");
                this.numberArray(example.target, "Example " + i + " target");

                const prediction = this.forward(example.inputs, layers);

                if (prediction.length !== example.target.length) {
                    throw new Error(
                        "Example " + i +
                        " target size does not match the network output."
                    );
                }
            }
        }

        // Trains on every example for the requested number of epochs.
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

            let currentLayers = this.copyLayers(layers);

            this.validateDataset(currentLayers, examples);

            const initialLoss = this.evaluateDataset(
                currentLayers,
                examples
            );

            const lossHistory = [];

            for (let epoch = 0; epoch < epochs; epoch++) {
                // Train once on every example in this epoch.
                for (const example of examples) {
                    const result = this.trainOne(
                        example.inputs,
                        currentLayers,
                        example.target,
                        learningRate
                    );

                    currentLayers = result.updatedLayers;
                }

                // Measure loss after finishing the complete epoch.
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

        // ==================================================
        // TEXT TOKENIZER
        // ==================================================

        // Special tokens have permanent positions in every vocabulary.
        //
        // ID 0 = padding
        // ID 1 = unknown word
        // ID 2 = beginning of a sequence
        // ID 3 = end of a sequence

        get specialTokens() {
            return ["<PAD>", "<UNK>", "<BOS>", "<EOS>"];
        }

        // Splits text into lowercase words, contractions, numbers, and punctuation.
        tokenize(text) {
            if (typeof text !== "string") {
                throw new Error("Text must be a string.");
            }

            // Normalize different forms of the same character.
            // Lowercase makes "Hello" and "hello" the same token.
            const normalized = text.normalize("NFKC").toLowerCase();

            // Keep apostrophes inside contractions such as "don't".
            // Separate punctuation so it can receive its own vocabulary ID.
            const matches = normalized.match(
                /[\p{L}\p{N}]+(?:['’][\p{L}\p{N}]+)*|[^\s\p{L}\p{N}]/gu
            );

            return matches || [];
        }

        // ==================================================
        // VOCABULARY
        // ==================================================

        // Checks whether a vocabulary has the required structure.
        validateVocabulary(vocabulary) {
            if (!vocabulary || typeof vocabulary !== "object" ||
                !Array.isArray(vocabulary.tokens)) {
                throw new Error(
                    'Vocabulary must look like {"tokens":[...]} .'
                );
            }

            const special = this.specialTokens;

            if (vocabulary.tokens.length < special.length) {
                throw new Error("Vocabulary is missing special tokens.");
            }

            // These four IDs must never change.
            for (let i = 0; i < special.length; i++) {
                if (vocabulary.tokens[i] !== special[i]) {
                    throw new Error(
                        "Vocabulary special tokens must occupy IDs 0 through 3."
                    );
                }
            }

            const seen = new Set();

            for (const token of vocabulary.tokens) {
                if (typeof token !== "string" || token.length === 0) {
                    throw new Error("Vocabulary tokens must be non-empty strings.");
                }

                if (seen.has(token)) {
                    throw new Error("Vocabulary contains a duplicate token: " + token);
                }

                seen.add(token);
            }

            return true;
        }

        // Builds a new vocabulary from text.
        createVocabularyFromText(text) {
            const words = this.tokenize(text);
            const tokens = this.specialTokens.slice();
            const seen = new Set(tokens);

            // Give each new token the next available ID.
            for (const word of words) {
                if (!seen.has(word)) {
                    tokens.push(word);
                    seen.add(word);
                }
            }

            return { tokens };
        }

        // Adds new words without changing any existing token IDs.
        addTextToVocabulary(text, vocabulary) {
            this.validateVocabulary(vocabulary);

            const words = this.tokenize(text);
            const updatedTokens = vocabulary.tokens.slice();
            const seen = new Set(updatedTokens);

            for (const word of words) {
                if (!seen.has(word)) {
                    updatedTokens.push(word);
                    seen.add(word);
                }
            }

            return { tokens: updatedTokens };
        }

        // Finds the numeric ID of a token.
        // Unknown tokens use the UNK ID, which is 1.
        getTokenID(token, vocabulary) {
            const id = vocabulary.tokens.indexOf(token);

            return id === -1 ? 1 : id;
        }

        // ==================================================
        // TEXT ENCODING
        // ==================================================

        // Turns text into numerical IDs.
        // BOS and EOS mark where the text sequence begins and ends.
        encodeTextToIDs(text, vocabulary) {
            this.validateVocabulary(vocabulary);

            const words = this.tokenize(text);
            const ids = [];

            // Beginning of sequence.
            ids.push(2);

            for (const word of words) {
                ids.push(this.getTokenID(word, vocabulary));
            }

            // End of sequence.
            ids.push(3);

            return ids;
        }

        // ==================================================
        // TEXT DECODING
        // ==================================================

        // Converts numerical IDs back into readable text.
        decodeIDsToText(ids, vocabulary) {
            this.validateVocabulary(vocabulary);

            if (!Array.isArray(ids)) {
                throw new Error("Token IDs must be an array.");
            }

            const decodedTokens = [];

            for (const id of ids) {
                if (!Number.isInteger(id)) {
                    throw new Error("Every token ID must be a whole number.");
                }

                if (id < 0 || id >= vocabulary.tokens.length) {
                    throw new Error("Token ID " + id + " is outside the vocabulary.");
                }

                const token = vocabulary.tokens[id];

                // Padding and beginning markers are not visible in normal text.
                if (token === "<PAD>" || token === "<BOS>") {
                    continue;
                }

                // Stop reading when the sequence ends.
                if (token === "<EOS>") {
                    break;
                }

                decodedTokens.push(token);
            }

            // Put spaces between words, but attach common punctuation.
            let output = decodedTokens.join(" ");

            output = output
                .replace(/\s+([,.;:!?%])/gu, "$1")
                .replace(/([([{])\s+/gu, "$1")
                .replace(/\s+([)\]}])/gu, "$1");

            return output;
        }

        // ==================================================
        // ORIGINAL SCRATCH BLOCK FUNCTIONS
        // ==================================================

        calculateNeuron(args) {
            const x1 = Number(args.X1);
            const x2 = Number(args.X2);
            const w1 = Number(args.W1);
            const w2 = Number(args.W2);
            const bias = Number(args.BIAS);

            return x1 * w1 + x2 * w2 + bias;
        }

        relu(args) {
            return Math.max(0, Number(args.X));
        }

        sigmoid(args) {
            const x = Number(args.X);

            if (x >= 0) {
                return 1 / (1 + Math.exp(-x));
            }

            const exp = Math.exp(x);
            return exp / (1 + exp);
        }

        tanh(args) {
            return Math.tanh(Number(args.X));
        }

        calculateLayer(args) {
            return this.report(() => {
                const inputs = this.numberArray(
                    this.parseJSON(args.INPUTS, "Inputs"),
                    "Inputs"
                );

                const weights = this.parseJSON(args.WEIGHTS, "Weights");
                const biases = this.parseJSON(args.BIASES, "Biases");

                return this.layerForward(
                    inputs,
                    weights,
                    biases,
                    args.ACTIVATION
                );
            });
        }

        calculateNetwork(args) {
            return this.report(() => {
                const inputs = this.parseJSON(args.INPUTS, "Inputs");
                const layers = this.parseJSON(args.LAYERS, "Layers");

                return this.forward(inputs, layers);
            });
        }

        calculateMSE(args) {
            return this.report(() => {
                const target = this.parseJSON(args.TARGET, "Target");
                const prediction = this.parseJSON(args.PREDICTION, "Prediction");

                return this.mse(target, prediction);
            });
        }

        calculateMAE(args) {
            return this.report(() => {
                const target = this.parseJSON(args.TARGET, "Target");
                const prediction = this.parseJSON(args.PREDICTION, "Prediction");

                return this.mae(target, prediction);
            });
        }

        calculateMSEDerivative(args) {
            return this.report(() => {
                const target = this.parseJSON(args.TARGET, "Target");
                const prediction = this.parseJSON(args.PREDICTION, "Prediction");

                return this.mseDerivative(target, prediction);
            });
        }

        calculateMAEDerivative(args) {
            return this.report(() => {
                const target = this.parseJSON(args.TARGET, "Target");
                const prediction = this.parseJSON(args.PREDICTION, "Prediction");

                return this.maeDerivative(target, prediction);
            });
        }

        calculateBackpropagation(args) {
            return this.report(() => {
                const inputs = this.parseJSON(args.INPUTS, "Inputs");
                const layers = this.parseJSON(args.LAYERS, "Layers");
                const target = this.parseJSON(args.TARGET, "Target");

                return this.backpropagation(inputs, layers, target);
            });
        }

        trainNetwork(args) {
            return this.report(() => {
                const inputs = this.parseJSON(args.INPUTS, "Inputs");
                const layers = this.parseJSON(args.LAYERS, "Layers");
                const target = this.parseJSON(args.TARGET, "Target");
                const learningRate = Number(args.RATE);

                return this.trainOne(
                    inputs,
                    layers,
                    target,
                    learningRate
                );
            });
        }

        trainDataset(args) {
            return this.report(() => {
                const layers = this.parseJSON(args.LAYERS, "Layers");
                const examples = this.parseJSON(args.EXAMPLES, "Examples");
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

        // ==================================================
        // NEW SCRATCH TEXT BLOCK FUNCTIONS
        // ==================================================

        // Returns the tokens in a sentence as JSON.
        tokenizeText(args) {
            return this.report(() => {
                return this.tokenize(args.TEXT);
            });
        }

        // Creates a new vocabulary from text.
        createVocabulary(args) {
            return this.report(() => {
                return this.createVocabularyFromText(args.TEXT);
            });
        }

        // Adds text to a vocabulary without changing old IDs.
        addToVocabulary(args) {
            return this.report(() => {
                const vocabulary = this.parseJSON(
                    args.VOCAB,
                    "Vocabulary"
                );

                return this.addTextToVocabulary(
                    args.TEXT,
                    vocabulary
                );
            });
        }

        // Converts text into numerical IDs.
        encodeText(args) {
            return this.report(() => {
                const vocabulary = this.parseJSON(
                    args.VOCAB,
                    "Vocabulary"
                );

                return this.encodeTextToIDs(
                    args.TEXT,
                    vocabulary
                );
            });
        }

        // Converts numerical IDs back into text.
        decodeTokens(args) {
            return this.report(() => {
                const ids = this.parseJSON(
                    args.TOKENS,
                    "Token IDs"
                );

                const vocabulary = this.parseJSON(
                    args.VOCAB,
                    "Vocabulary"
                );

                return this.decodeIDsToText(
                    ids,
                    vocabulary
                );
            });
        }

        // Returns the number of tokens in a vocabulary.
        vocabularySize(args) {
            return this.report(() => {
                const vocabulary = this.parseJSON(
                    args.VOCAB,
                    "Vocabulary"
                );

                this.validateVocabulary(vocabulary);

                return vocabulary.tokens.length;
            });
        }
    }

    Scratch.extensions.register(new MyAI());
})(Scratch);
